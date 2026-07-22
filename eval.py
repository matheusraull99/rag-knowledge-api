"""Avaliação offline do retrieval (MLOps-lite).

Roda um conjunto fixo de perguntas com o documento-fonte esperado e mede:
- **Hit rate @ k**: a fonte correta apareceu entre os top-k trechos?
- **MRR (Mean Reciprocal Rank)**: em que posição a fonte correta apareceu?

Não depende da API estar no ar nem de chave de LLM — avalia apenas a etapa
de retrieval, que é determinística e barata de medir a cada mudança de
chunking/embedding.

Uso: python eval.py
"""

from __future__ import annotations

import time

from dotenv import load_dotenv

import rag_core as rc

TOP_K = 4

CASOS = [
    {
        "pergunta": "Qual o prazo máximo para pedir reembolso de uma despesa?",
        "doc_esperado": "politica_reembolso.md",
    },
    {
        "pergunta": "Quanto a empresa paga por quilômetro rodado em carro próprio?",
        "doc_esperado": "politica_reembolso.md",
    },
    {
        "pergunta": "Como funciona o adiantamento para viagens longas?",
        "doc_esperado": "politica_reembolso.md",
    },
    {
        "pergunta": "O que acontece nos primeiros 90 dias de um novo colaborador?",
        "doc_esperado": "onboarding_novos_colaboradores.md",
    },
    {
        "pergunta": "Quem é o buddy e por quanto tempo ele acompanha o novato?",
        "doc_esperado": "onboarding_novos_colaboradores.md",
    },
    {
        "pergunta": "Qual o valor do vale-refeição por dia?",
        "doc_esperado": "faq_beneficios.md",
    },
    {
        "pergunta": "Tenho direito a folga no meu aniversário?",
        "doc_esperado": "faq_beneficios.md",
    },
    {
        "pergunta": "Com quanta antecedência preciso solicitar minhas férias?",
        "doc_esperado": "procedimento_ferias.md",
    },
    {
        "pergunta": "Posso vender dias de férias? Quantos?",
        "doc_esperado": "procedimento_ferias.md",
    },
    {
        "pergunta": "Esqueci minha senha e perdi o segundo fator, o que eu faço?",
        "doc_esperado": "suporte_ti.md",
    },
    {
        "pergunta": "Quantos dias por semana preciso ir ao escritório?",
        "doc_esperado": "politica_home_office.md",
    },
    {
        "pergunta": "Existe ajuda de custo para internet no home office?",
        "doc_esperado": "politica_home_office.md",
    },
]


def main() -> None:
    load_dotenv()
    index = rc.load_index()
    print(
        f"Avaliando retrieval — {len(CASOS)} perguntas | top_k={TOP_K} | "
        f"modo_embeddings={index['modo']} | chunks={len(index['linhas'])}\n"
    )

    hits = 0
    soma_rr = 0.0
    inicio = time.perf_counter()

    for i, caso in enumerate(CASOS, start=1):
        qvec = rc.embed_query(caso["pergunta"], index)
        resultados = rc.search(index, qvec, top_k=TOP_K)
        docs = [r["doc"] for r in resultados]

        if caso["doc_esperado"] in docs:
            posicao = docs.index(caso["doc_esperado"]) + 1
            hits += 1
            soma_rr += 1.0 / posicao
            status = f"HIT  (posição {posicao})"
        else:
            status = f"MISS (veio: {docs[0]})"

        print(f"  {i:>2}. {status:<28} {caso['pergunta']}")

    duracao = time.perf_counter() - inicio
    hit_rate = hits / len(CASOS)
    mrr = soma_rr / len(CASOS)

    print("\n" + "=" * 62)
    print("RELATÓRIO DE AVALIAÇÃO — RETRIEVAL")
    print("=" * 62)
    print(f"  Perguntas avaliadas : {len(CASOS)}")
    print(f"  Hit rate @ {TOP_K}        : {hit_rate:.0%} ({hits}/{len(CASOS)})")
    print(f"  MRR                 : {mrr:.3f}")
    print(f"  Tempo total         : {duracao:.2f}s")
    print("=" * 62)

    if hit_rate < 0.8:
        print("\nATENÇÃO: hit rate abaixo de 80% — revise chunking/embeddings.")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
