"""Núcleo do RAG: chunking, embeddings (Gemini ou TF-IDF hashing), busca e geração.

Este módulo é compartilhado por ingest.py, app.py e eval.py. Ele funciona em
dois modos, decididos automaticamente pela presença da variável de ambiente
GEMINI_API_KEY:

- **gemini**: embeddings via API REST (text-embedding-004) e resposta gerada
  por LLM (gemini-2.5-flash com fallback de modelos em 429/404).
- **offline**: embeddings TF-IDF com hashing (sem dependências extras) e
  resposta extrativa (devolve os trechos mais relevantes). Garante que o
  projeto rode de ponta a ponta sem nenhuma chave de API.

O modo de *retrieval* fica gravado no banco no momento da ingestão (a matriz
de embeddings precisa ser consistente com o vetor da pergunta). O modo de
*geração* é decidido a cada requisição.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sqlite3
import time
import unicodedata

import numpy as np
import requests

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.environ.get("RAG_DB_PATH", os.path.join(BASE_DIR, "knowledge.db"))
DOCS_DIR = os.path.join(BASE_DIR, "base_conhecimento")

GEMINI_BASE = "https://generativelanguage.googleapis.com/v1beta/models"
EMBED_MODEL = "text-embedding-004"
LLM_MODELS = ["gemini-2.5-flash", "gemini-3-flash-preview", "gemini-3.1-flash-lite"]

HASH_DIM = 512  # dimensão do vetor no modo offline (TF-IDF com hashing)

STOPWORDS = {
    "a", "o", "as", "os", "um", "uma", "uns", "umas", "de", "do", "da", "dos",
    "das", "em", "no", "na", "nos", "nas", "por", "para", "com", "sem", "sob",
    "e", "ou", "que", "se", "ao", "aos", "à", "às", "é", "são", "ser", "foi",
    "como", "mais", "menos", "muito", "qual", "quais", "quando", "onde", "quem",
    "meu", "minha", "seu", "sua", "este", "esta", "isso", "esse", "essa", "pelo",
    "pela", "não", "sim", "há", "já", "também", "até", "entre", "sobre",
}

TOKEN_RE = re.compile(r"[a-z0-9]+")


# ---------------------------------------------------------------------------
# Utilidades de texto
# ---------------------------------------------------------------------------

def get_api_key() -> str | None:
    """Retorna a GEMINI_API_KEY do ambiente, ou None (modo offline)."""
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    return key or None


def strip_accents(texto: str) -> str:
    return "".join(
        c for c in unicodedata.normalize("NFKD", texto) if not unicodedata.combining(c)
    )


def tokenize(texto: str) -> list[str]:
    texto = strip_accents(texto.lower())
    return [t for t in TOKEN_RE.findall(texto) if len(t) > 1 and t not in STOPWORDS]


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------

def chunk_document(texto: str, max_chars: int = 900, overlap_chars: int = 180) -> list[str]:
    """Divide um documento em chunks por seção (heading) e parágrafo.

    - Headings markdown (#, ##, ...) iniciam uma nova seção; o título da seção
      é prefixado em cada chunk para dar contexto ao retrieval.
    - Parágrafos são acumulados até ~max_chars; ao fechar um chunk, o próximo
      começa com a cauda do anterior (overlap) para não perder contexto no corte.
    """
    linhas = texto.splitlines()
    secoes: list[tuple[str, list[str]]] = []  # (titulo, paragrafos)
    titulo_atual = ""
    buffer: list[str] = []

    def fecha_paragrafos(brutos: list[str]) -> list[str]:
        blocos = re.split(r"\n\s*\n", "\n".join(brutos))
        return [re.sub(r"\s+", " ", b).strip() for b in blocos if b.strip()]

    for linha in linhas:
        m = re.match(r"^(#{1,6})\s+(.*)$", linha)
        if m:
            if buffer:
                secoes.append((titulo_atual, fecha_paragrafos(buffer)))
                buffer = []
            titulo_atual = m.group(2).strip()
        else:
            buffer.append(linha)
    if buffer:
        secoes.append((titulo_atual, fecha_paragrafos(buffer)))

    chunks: list[str] = []
    for titulo, paragrafos in secoes:
        if not paragrafos:
            continue
        prefixo = f"[{titulo}] " if titulo else ""
        atual = ""
        for p in paragrafos:
            candidato = (atual + "\n" + p).strip() if atual else p
            if atual and len(candidato) > max_chars:
                chunks.append(prefixo + atual)
                cauda = atual[-overlap_chars:]
                atual = (cauda + "\n" + p).strip()
            else:
                atual = candidato
        if atual:
            chunks.append(prefixo + atual)
    return chunks


# ---------------------------------------------------------------------------
# Embeddings — modo offline (TF-IDF com hashing, sem sklearn)
# ---------------------------------------------------------------------------

def _hash_bucket(token: str) -> int:
    return int(hashlib.md5(token.encode("utf-8")).hexdigest(), 16) % HASH_DIM


def compute_idf(textos: list[str]) -> np.ndarray:
    """IDF por bucket de hash, calculado sobre o corpus na ingestão."""
    n = len(textos)
    df = np.zeros(HASH_DIM, dtype=np.float64)
    for texto in textos:
        buckets = {_hash_bucket(t) for t in tokenize(texto)}
        for b in buckets:
            df[b] += 1
    return np.log((1.0 + n) / (1.0 + df)) + 1.0


def tfidf_vector(texto: str, idf: np.ndarray) -> np.ndarray:
    vec = np.zeros(HASH_DIM, dtype=np.float64)
    for token in tokenize(texto):
        vec[_hash_bucket(token)] += 1.0
    mask = vec > 0
    vec[mask] = (1.0 + np.log(vec[mask])) * idf[mask]
    norma = np.linalg.norm(vec)
    if norma > 0:
        vec /= norma
    return vec.astype(np.float32)


# ---------------------------------------------------------------------------
# Embeddings — modo Gemini (API REST)
# ---------------------------------------------------------------------------

def gemini_embed(texto: str, api_key: str, task_type: str = "RETRIEVAL_DOCUMENT",
                 tentativas: int = 3) -> np.ndarray:
    url = f"{GEMINI_BASE}/{EMBED_MODEL}:embedContent?key={api_key}"
    payload = {
        "model": f"models/{EMBED_MODEL}",
        "content": {"parts": [{"text": texto}]},
        "taskType": task_type,
    }
    ultimo_erro: Exception | None = None
    for i in range(tentativas):
        try:
            resp = requests.post(url, json=payload, timeout=30)
            if resp.status_code == 429:
                time.sleep(2 ** (i + 1))
                ultimo_erro = RuntimeError("429 rate limit no embedContent")
                continue
            resp.raise_for_status()
            valores = resp.json()["embedding"]["values"]
            vec = np.asarray(valores, dtype=np.float32)
            norma = np.linalg.norm(vec)
            return vec / norma if norma > 0 else vec
        except requests.RequestException as exc:  # rede, timeout, 5xx
            ultimo_erro = exc
            time.sleep(1 + i)
    raise RuntimeError(f"Falha ao gerar embedding via Gemini: {ultimo_erro}")


# ---------------------------------------------------------------------------
# Índice em SQLite
# ---------------------------------------------------------------------------

def salvar_indice(registros: list[dict], modo: str, dim: int,
                  idf: np.ndarray | None = None, db_path: str | None = None) -> None:
    """Grava chunks + metadados. `registros`: [{doc, texto, embedding(np)}]."""
    db_path = db_path or DB_PATH
    con = sqlite3.connect(db_path)
    try:
        con.executescript(
            """
            DROP TABLE IF EXISTS chunks;
            DROP TABLE IF EXISTS meta;
            CREATE TABLE chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                doc TEXT NOT NULL,
                texto TEXT NOT NULL,
                embedding BLOB NOT NULL
            );
            CREATE TABLE meta (chave TEXT PRIMARY KEY, valor TEXT NOT NULL);
            """
        )
        con.executemany(
            "INSERT INTO chunks (doc, texto, embedding) VALUES (?, ?, ?)",
            [
                (r["doc"], r["texto"], r["embedding"].astype(np.float32).tobytes())
                for r in registros
            ],
        )
        meta = {"modo_embeddings": modo, "dim": str(dim), "criado_em": time.strftime("%Y-%m-%dT%H:%M:%S")}
        if idf is not None:
            meta["idf"] = json.dumps(idf.tolist())
        con.executemany("INSERT INTO meta (chave, valor) VALUES (?, ?)", meta.items())
        con.commit()
    finally:
        con.close()


def load_index(db_path: str | None = None) -> dict:
    """Carrega o índice inteiro em memória (matriz numpy + linhas)."""
    db_path = db_path or DB_PATH
    if not os.path.exists(db_path):
        raise FileNotFoundError(
            f"Banco {db_path} não encontrado. Rode `python ingest.py` primeiro."
        )
    con = sqlite3.connect(db_path)
    try:
        meta = dict(con.execute("SELECT chave, valor FROM meta").fetchall())
        dim = int(meta["dim"])
        linhas = con.execute("SELECT id, doc, texto, embedding FROM chunks ORDER BY id").fetchall()
    finally:
        con.close()
    if not linhas:
        raise RuntimeError("Índice vazio: rode `python ingest.py` novamente.")
    matriz = np.vstack(
        [np.frombuffer(blob, dtype=np.float32) for (_, _, _, blob) in linhas]
    ).reshape(len(linhas), dim)
    idf = None
    if "idf" in meta:
        idf = np.asarray(json.loads(meta["idf"]), dtype=np.float64)
    return {
        "matriz": matriz,
        "linhas": [(i, doc, texto) for (i, doc, texto, _) in linhas],
        "modo": meta["modo_embeddings"],
        "dim": dim,
        "idf": idf,
    }


# ---------------------------------------------------------------------------
# Busca e geração
# ---------------------------------------------------------------------------

def embed_query(pergunta: str, index: dict) -> np.ndarray:
    """Vetoriza a pergunta no MESMO modo usado na ingestão."""
    if index["modo"] == "gemini":
        api_key = get_api_key()
        if not api_key:
            raise RuntimeError(
                "Índice foi criado com embeddings Gemini, mas GEMINI_API_KEY "
                "não está definida. Rode `python ingest.py` sem chave para "
                "reconstruir o índice em modo offline."
            )
        return gemini_embed(pergunta, api_key, task_type="RETRIEVAL_QUERY")
    return tfidf_vector(pergunta, index["idf"])


def search(index: dict, qvec: np.ndarray, top_k: int = 4) -> list[dict]:
    """Top-k por similaridade de cosseno (vetores já normalizados → dot)."""
    scores = index["matriz"] @ qvec.astype(np.float32)
    ordem = np.argsort(scores)[::-1][:top_k]
    resultados = []
    for pos in ordem:
        chunk_id, doc, texto = index["linhas"][pos]
        resultados.append(
            {"id": chunk_id, "doc": doc, "texto": texto, "score": round(float(scores[pos]), 4)}
        )
    return resultados


def montar_prompt(pergunta: str, contextos: list[dict]) -> str:
    blocos = "\n\n".join(f"[fonte: {c['doc']}]\n{c['texto']}" for c in contextos)
    return (
        "Você é o assistente da base de conhecimento interna da Nimbus Tecnologia.\n"
        "Responda em português, de forma direta e objetiva, usando SOMENTE as "
        "informações do CONTEXTO abaixo.\n"
        "Cite as fontes usadas no formato [fonte: nome_do_arquivo].\n"
        "Se a resposta não estiver no contexto, diga explicitamente que não "
        "encontrou a informação na base de conhecimento.\n\n"
        f"CONTEXTO:\n{blocos}\n\n"
        f"PERGUNTA: {pergunta}\n\nRESPOSTA:"
    )


def gemini_generate(prompt: str, api_key: str) -> tuple[str, str]:
    """Chama o LLM com fallback de modelos em 429/404. Retorna (texto, modelo)."""
    ultimo_erro = "sem detalhes"
    for modelo in LLM_MODELS:
        url = f"{GEMINI_BASE}/{modelo}:generateContent?key={api_key}"
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.2, "maxOutputTokens": 1024},
        }
        try:
            resp = requests.post(url, json=payload, timeout=60)
        except requests.RequestException as exc:
            ultimo_erro = f"{modelo}: {exc}"
            continue
        if resp.status_code in (404, 429):
            ultimo_erro = f"{modelo}: HTTP {resp.status_code}"
            continue
        resp.raise_for_status()
        data = resp.json()
        try:
            texto = data["candidates"][0]["content"]["parts"][0]["text"].strip()
        except (KeyError, IndexError):
            ultimo_erro = f"{modelo}: resposta sem candidates ({json.dumps(data)[:200]})"
            continue
        return texto, modelo
    raise RuntimeError(f"Todos os modelos falharam. Último erro: {ultimo_erro}")


def resposta_extrativa(contextos: list[dict]) -> str:
    """Fallback offline: devolve os trechos mais relevantes, com fonte."""
    partes = [
        f"{i}. [fonte: {c['doc']}] {c['texto']}"
        for i, c in enumerate(contextos, start=1)
    ]
    return (
        "Modo offline (sem GEMINI_API_KEY) — trechos mais relevantes da base:\n\n"
        + "\n\n".join(partes)
    )


def answer(pergunta: str, contextos: list[dict]) -> tuple[str, str, str]:
    """Gera a resposta final. Retorna (resposta, modo_geracao, modelo)."""
    api_key = get_api_key()
    if api_key:
        prompt = montar_prompt(pergunta, contextos)
        texto, modelo = gemini_generate(prompt, api_key)
        return texto, "llm", modelo
    return resposta_extrativa(contextos), "extrativo", "offline"


def estimar_tokens(*textos: str) -> int:
    """Estimativa simples (~4 caracteres por token) para observabilidade."""
    return sum(len(t) for t in textos) // 4
