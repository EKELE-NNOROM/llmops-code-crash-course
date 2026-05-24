"""
17_reranking.py

Purpose:
Demonstrates reranking in a retrieval pipeline.

Why reranking matters:
- First-stage retrieval (vector or keyword search) is fast but approximate.
- A reranker rescores a small candidate set with a more accurate model.
- Typical pattern: retrieve top 20–50, rerank to top 3–5 for the LLM.

This example uses two stages:
1. Coarse retrieval with TF-IDF cosine similarity.
2. Reranking with a richer lexical overlap score (stand-in for a cross-encoder).

In production, rerankers often include:
- Cohere Rerank
- cross-encoder models (e.g. ms-marco-MiniLM)
- LLM-based reranking for high-stakes domains
"""

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


DOCUMENTS = [
    "Employees receive 15 vacation days per year after probation.",
    "Meal expenses above $50 require manager approval.",
    "VPN access requires multi-factor authentication.",
    "Vacation requests must be submitted two weeks in advance.",
    "Remote workers may expense home internet up to $75 monthly.",
]


def coarse_retrieve(question: str, top_k: int = 5) -> list[dict]:
    """Fast first-stage retrieval."""
    vectorizer = TfidfVectorizer()
    vectors = vectorizer.fit_transform(DOCUMENTS)
    query_vector = vectorizer.transform([question])
    scores = cosine_similarity(query_vector, vectors).flatten()
    ranked = scores.argsort()[::-1][:top_k]
    return [{"text": DOCUMENTS[i], "score": float(scores[i]), "index": i} for i in ranked]


def rerank_score(question: str, document: str) -> float:
    """
    Stand-in for a cross-encoder reranker.

    Combines query–document cosine similarity with token overlap
    to mimic a more precise second-stage score.
    """
    vectorizer = TfidfVectorizer()
    vectors = vectorizer.fit_transform([question, document])
    semantic = cosine_similarity(vectors[0:1], vectors[1:2])[0][0]

    query_tokens = set(question.lower().split())
    doc_tokens = set(document.lower().split())
    overlap = len(query_tokens & doc_tokens) / max(len(query_tokens), 1)

    return 0.7 * semantic + 0.3 * overlap


def rerank(question: str, candidates: list[dict], top_k: int = 2) -> list[dict]:
    """Rescores coarse candidates and returns the best after reranking."""
    for item in candidates:
        item["rerank_score"] = rerank_score(question, item["text"])

    return sorted(candidates, key=lambda x: x["rerank_score"], reverse=True)[:top_k]


def retrieve_with_reranking(question: str, coarse_k: int = 5, final_k: int = 2) -> list[dict]:
    candidates = coarse_retrieve(question, top_k=coarse_k)
    return rerank(question, candidates, top_k=final_k)


if __name__ == "__main__":
    question = "How many vacation days do employees get?"
    results = retrieve_with_reranking(question)

    print(f"Question: {question}\n")
    for rank, item in enumerate(results, start=1):
        print(f"Rank {rank} (rerank_score={item['rerank_score']:.3f})")
        print(f"  {item['text']}\n")
