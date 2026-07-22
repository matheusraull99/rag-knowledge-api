# RAG Knowledge API

API de base de conhecimento com **RAG (Retrieval-Augmented Generation)**: ingere documentos internos, indexa por similaridade vetorial e responde perguntas em linguagem natural citando as fontes — com observabilidade (logs estruturados e métricas) e avaliação automatizada do retrieval.

O projeto roda de ponta a ponta **sem nenhuma chave de API** (modo offline com TF-IDF + resposta extrativa) e, com uma `GEMINI_API_KEY`, passa a usar embeddings semânticos (`text-embedding-004`) e geração por LLM (`gemini-2.5-flash`, com fallback automático de modelos).

## Arquitetura

```mermaid
flowchart LR
    subgraph Ingestao["Ingestão (ingest.py)"]
        A[base_conhecimento/*.md] --> B["Chunking<br/>(seção + parágrafo, com overlap)"]
        B --> C{GEMINI_API_KEY?}
        C -- sim --> D["Embeddings Gemini<br/>text-embedding-004"]
        C -- não --> E["TF-IDF com hashing<br/>(offline, sem deps extras)"]
        D --> F[(SQLite<br/>chunks + meta)]
        E --> F
    end

    subgraph API["API (app.py)"]
        G[POST /ask] --> H["Embedding da pergunta<br/>(mesmo modo do índice)"]
        F --> I["Busca top-k<br/>similaridade de cosseno (numpy)"]
        H --> I
        I --> J{GEMINI_API_KEY?}
        J -- sim --> K["LLM gemini-2.5-flash<br/>fallback 3-flash-preview / 3.1-flash-lite"]
        J -- não --> L["Resposta extrativa<br/>(trechos top-k com fonte)"]
        K --> M["{resposta, fontes, latencia_ms}"]
        L --> M
    end

    subgraph Obs["Observabilidade"]
        N["logs/app.jsonl<br/>(JSON Lines)"]
        O["GET /metrics<br/>requests, latência média, tokens"]
        P["eval.py<br/>hit rate @ k + MRR"]
    end

    API -.-> N
    API -.-> O
    F -.-> P
```

## Como rodar

Requisitos: Python 3.11+ (testado em 3.13).

```powershell
# 1. Ambiente
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

# 2. (Opcional) chave da API — sem ela tudo funciona em modo offline
# Crie um arquivo .env com:
# GEMINI_API_KEY=sua_chave

# 3. Ingestão (chunking + embeddings + SQLite)
python ingest.py

# 4. Subir a API
uvicorn app:app --reload

# 5. Avaliar o retrieval
python eval.py
```

## Exemplo de request/response

```http
POST /ask
Content-Type: application/json

{"pergunta": "Qual o prazo para pedir reembolso?", "top_k": 4}
```

```json
{
  "resposta": "A solicitação de reembolso deve ser aberta em até 30 dias corridos após a data da despesa; pedidos fora do prazo são recusados automaticamente [fonte: politica_reembolso.md].",
  "fontes": [
    {"doc": "politica_reembolso.md", "score": 0.71}
  ],
  "latencia_ms": 842.3,
  "modo_geracao": "llm",
  "modelo": "gemini-2.5-flash"
}
```

Outros endpoints:

| Endpoint | Descrição |
|---|---|
| `GET /health` | status, quantidade de chunks indexados e modo de embeddings |
| `GET /metrics` | total de requests, erros, latência média e tokens estimados |
| `GET /docs` | Swagger UI gerado pelo FastAPI |

## Decisões de engenharia

**Chunking por estrutura, não por tamanho fixo.** Os documentos são divididos primeiro por heading (seção) e depois por parágrafo, acumulando até ~900 caracteres com overlap de ~180 na quebra. O título da seção é prefixado em cada chunk (`[Prazos] ...`), o que melhora muito o retrieval de perguntas curtas ("qual o prazo?") porque o contexto da seção viaja junto com o trecho. O overlap evita que uma regra cortada ao meio fique irrecuperável.

**Top-k = 4 por padrão.** Com uma base pequena e chunks de ~900 caracteres, k=4 cobre perguntas que atravessam seções sem inflar o prompt (custo e ruído crescem com k). O parâmetro é exposto no request (`top_k`, 1–10) para permitir tuning por caso de uso.

**Fallback offline como cidadão de primeira classe.** Sem `GEMINI_API_KEY`, os embeddings caem para TF-IDF com hashing (512 dimensões, IDF calculado no corpus durante a ingestão e persistido no SQLite) e a resposta vira extrativa. Isso mantém o projeto executável em qualquer máquina, serve de plano de contingência em produção (rate limit/outage do provedor) e permite testar o pipeline inteiro em CI sem segredos. O modo de embeddings usado fica gravado na tabela `meta` — a consulta sempre vetoriza a pergunta na mesma representação do índice, evitando comparação entre espaços vetoriais diferentes.

**Fallback de modelos de geração.** A chamada ao LLM tenta `gemini-2.5-flash` e, em `429` (rate limit) ou `404` (modelo indisponível), cai para `gemini-3-flash-preview` e depois `gemini-3.1-flash-lite`. Em produção, indisponibilidade de um modelo específico é rotina — a API degrada em vez de falhar.

**Avaliação automatizada do retrieval (`eval.py`).** Conjunto fixo de 12 perguntas com o documento-fonte esperado, medindo *hit rate @ 4* e *MRR*. Avaliar o retrieval isoladamente (sem LLM) torna o teste determinístico, gratuito e rápido — ideal para rodar a cada mudança de chunking ou embedding. O script retorna exit code 1 se o hit rate cair abaixo de 80%, o que permite usá-lo como gate em CI.

**Observabilidade desde o início.** Middleware registra toda requisição com latência em `logs/app.jsonl` (JSON Lines, fácil de ingerir em qualquer stack de logs); `/metrics` expõe contadores agregados (requests, erros, latência média, tokens estimados) e cada resposta inclui `latencia_ms` e headers `X-Request-Id`/`X-Latencia-Ms` para correlação.

**Dependências mínimas.** Apenas FastAPI/uvicorn, requests, numpy e python-dotenv. A busca vetorial é um produto de matriz numpy (vetores normalizados → cosseno = dot product), suficiente para bases de até dezenas de milhares de chunks; acima disso, o ponto de troca natural seria um índice aproximado (FAISS/pgvector) mantendo o mesmo contrato.

## Estrutura do projeto

```
rag-knowledge-api/
├── base_conhecimento/      # documentos-fonte (markdown)
├── rag_core.py             # chunking, embeddings, busca, geração
├── ingest.py               # pipeline de ingestão → SQLite
├── app.py                  # API FastAPI (/ask, /health, /metrics)
├── eval.py                 # avaliação do retrieval (hit rate + MRR)
├── requirements.txt
└── logs/                   # logs estruturados (gerado em runtime)
```
