"""RAG Knowledge API — FastAPI.

Endpoints:
- POST /ask     {"pergunta": "..."} → resposta com fontes e latência
- GET  /health  → status do serviço e do índice
- GET  /metrics → contadores de requests, latência média e tokens estimados

Observabilidade: middleware de latência + logging estruturado (JSON Lines)
em logs/app.jsonl.

Uso: uvicorn app:app --reload
"""

from __future__ import annotations

import json
import os
import time
import uuid
from contextlib import asynccontextmanager
from threading import Lock

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

import rag_core as rc

load_dotenv()

LOG_DIR = os.path.join(rc.BASE_DIR, "logs")
LOG_PATH = os.path.join(LOG_DIR, "app.jsonl")
os.makedirs(LOG_DIR, exist_ok=True)

STATE: dict = {}
METRICS = {
    "requests_total": 0,
    "ask_total": 0,
    "erros_total": 0,
    "latencia_soma_ms": 0.0,
    "tokens_estimados_total": 0,
}
_metrics_lock = Lock()
_log_lock = Lock()


def log_json(evento: str, **campos) -> None:
    linha = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "evento": evento, **campos}
    with _log_lock:
        with open(LOG_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(linha, ensure_ascii=False) + "\n")


@asynccontextmanager
async def lifespan(app: FastAPI):
    STATE["index"] = rc.load_index()
    log_json(
        "startup",
        chunks=len(STATE["index"]["linhas"]),
        modo_embeddings=STATE["index"]["modo"],
    )
    yield


app = FastAPI(
    title="RAG Knowledge API",
    description="Base de conhecimento interna com RAG (retrieval + geração).",
    version="1.0.0",
    lifespan=lifespan,
)


@app.middleware("http")
async def middleware_latencia(request: Request, call_next):
    request_id = uuid.uuid4().hex[:12]
    inicio = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:
        with _metrics_lock:
            METRICS["requests_total"] += 1
            METRICS["erros_total"] += 1
        log_json(
            "http_request",
            request_id=request_id,
            metodo=request.method,
            rota=request.url.path,
            status=500,
            latencia_ms=round((time.perf_counter() - inicio) * 1000, 1),
        )
        raise
    latencia_ms = (time.perf_counter() - inicio) * 1000
    with _metrics_lock:
        METRICS["requests_total"] += 1
        METRICS["latencia_soma_ms"] += latencia_ms
        if response.status_code >= 500:
            METRICS["erros_total"] += 1
    response.headers["X-Request-Id"] = request_id
    response.headers["X-Latencia-Ms"] = f"{latencia_ms:.1f}"
    log_json(
        "http_request",
        request_id=request_id,
        metodo=request.method,
        rota=request.url.path,
        status=response.status_code,
        latencia_ms=round(latencia_ms, 1),
    )
    return response


class PerguntaIn(BaseModel):
    pergunta: str = Field(min_length=3, description="Pergunta em linguagem natural")
    top_k: int = Field(default=4, ge=1, le=10, description="Quantidade de trechos recuperados")


@app.post("/ask")
def ask(body: PerguntaIn):
    index = STATE["index"]
    inicio = time.perf_counter()

    try:
        qvec = rc.embed_query(body.pergunta, index)
        resultados = rc.search(index, qvec, top_k=body.top_k)
        resposta, modo_geracao, modelo = rc.answer(body.pergunta, resultados)
    except RuntimeError as exc:
        log_json("ask_erro", pergunta=body.pergunta, erro=str(exc))
        raise HTTPException(status_code=502, detail=str(exc))

    latencia_ms = round((time.perf_counter() - inicio) * 1000, 1)
    tokens = rc.estimar_tokens(body.pergunta, resposta, *[r["texto"] for r in resultados])

    fontes = []
    for r in resultados:
        if r["doc"] not in [f["doc"] for f in fontes]:
            fontes.append({"doc": r["doc"], "score": r["score"]})

    with _metrics_lock:
        METRICS["ask_total"] += 1
        METRICS["tokens_estimados_total"] += tokens

    log_json(
        "ask",
        pergunta=body.pergunta,
        top_k=body.top_k,
        fontes=[f["doc"] for f in fontes],
        modo_geracao=modo_geracao,
        modelo=modelo,
        latencia_ms=latencia_ms,
        tokens_estimados=tokens,
    )
    return {
        "resposta": resposta,
        "fontes": fontes,
        "latencia_ms": latencia_ms,
        "modo_geracao": modo_geracao,
        "modelo": modelo,
    }


@app.get("/health")
def health():
    index = STATE.get("index")
    return {
        "status": "ok",
        "chunks_indexados": len(index["linhas"]) if index else 0,
        "modo_embeddings": index["modo"] if index else None,
        "geracao": "llm" if rc.get_api_key() else "extrativo",
    }


@app.get("/metrics")
def metrics():
    with _metrics_lock:
        total = METRICS["requests_total"]
        return {
            "requests_total": total,
            "ask_total": METRICS["ask_total"],
            "erros_total": METRICS["erros_total"],
            "latencia_media_ms": round(METRICS["latencia_soma_ms"] / total, 1) if total else 0.0,
            "tokens_estimados_total": METRICS["tokens_estimados_total"],
        }
