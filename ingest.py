"""Ingestão da base de conhecimento.

Lê os documentos .md/.txt de base_conhecimento/, faz chunking por seção e
parágrafo (com overlap), gera embeddings e grava tudo em SQLite.

- Com GEMINI_API_KEY definida: embeddings semânticos via text-embedding-004.
- Sem chave (ou em falha de API): fallback para TF-IDF com hashing, 100%
  offline. O modo usado fica registrado na tabela `meta` para que a consulta
  use sempre a mesma representação vetorial.

Uso: python ingest.py
"""

from __future__ import annotations

import glob
import os
import sys
import time

import numpy as np
from dotenv import load_dotenv

import rag_core as rc


def carregar_documentos() -> list[tuple[str, str]]:
    padroes = [os.path.join(rc.DOCS_DIR, "*.md"), os.path.join(rc.DOCS_DIR, "*.txt")]
    caminhos = sorted(sum((glob.glob(p) for p in padroes), []))
    if not caminhos:
        print(f"Nenhum documento encontrado em {rc.DOCS_DIR}", file=sys.stderr)
        sys.exit(1)
    docs = []
    for caminho in caminhos:
        with open(caminho, "r", encoding="utf-8") as f:
            docs.append((os.path.basename(caminho), f.read()))
    return docs


def main() -> None:
    load_dotenv()
    inicio = time.perf_counter()
    api_key = rc.get_api_key()

    docs = carregar_documentos()
    print(f"Documentos encontrados: {len(docs)}")

    registros: list[dict] = []
    for nome, texto in docs:
        chunks = rc.chunk_document(texto)
        print(f"  - {nome}: {len(chunks)} chunks")
        for chunk in chunks:
            registros.append({"doc": nome, "texto": chunk})

    textos = [r["texto"] for r in registros]
    modo, dim, idf = "tfidf_hash", rc.HASH_DIM, None

    if api_key:
        print("GEMINI_API_KEY detectada — gerando embeddings via text-embedding-004...")
        try:
            for i, registro in enumerate(registros, start=1):
                registro["embedding"] = rc.gemini_embed(registro["texto"], api_key)
                if i % 10 == 0 or i == len(registros):
                    print(f"    embeddings: {i}/{len(registros)}")
            modo, dim = "gemini", len(registros[0]["embedding"])
        except RuntimeError as exc:
            print(f"AVISO: falha na API de embeddings ({exc}); usando fallback offline.")
            api_key = None

    if not api_key:
        print("Modo offline — embeddings TF-IDF com hashing (sem chamadas externas).")
        idf = rc.compute_idf(textos)
        for registro in registros:
            registro["embedding"] = rc.tfidf_vector(registro["texto"], idf)

    rc.salvar_indice(registros, modo=modo, dim=dim, idf=idf)
    duracao = time.perf_counter() - inicio
    print(
        f"\nIngestão concluída: {len(registros)} chunks de {len(docs)} documentos "
        f"gravados em {rc.DB_PATH} (modo={modo}, dim={dim}) em {duracao:.1f}s."
    )


if __name__ == "__main__":
    main()
