"""
22_hybrid_retrieval.py

Purpose:
Demonstrates hybrid retrieval — combining keyword and semantic search.

Why hybrid retrieval matters:
- Vector search captures meaning but can miss exact identifiers (SKUs, error codes).
- Keyword search (BM25 / sparse) excels at rare tokens and exact phrases.
- Hybrid systems merge both signals for more robust recall.

This example combines:
1. Sparse scores from TF-IDF cosine similarity (keyword-like signal).
2. Dense-style scores from a second TF-IDF pass with different preprocessing
   (simplified stand-in; production uses embedding models).
3. Reciprocal Rank Fusion (RRF) to merge ranked lists without tuning weights.

In production, hybrid stacks often use:
- Elasticsearch/OpenSearch + vector DB
- Weaviate/Qdrant with sparse+dense vectors
- Pinecone hybrid search
"""

from collections import defaultdict

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


DOCUMENTS = [
    "Employees receive 15 vacation days per year after probation.",
    "Error code VPN-401 means MFA is required for remote access.",
    "Meal expenses above $50 require manager approval.",
    "Policy ID HR-PTO-15 defines the vacation accrual schedule.",
    "VPN setup requires multi-factor authentication.",
]


def sparse_search(query: str, top_k: int = 5) -> list[tuple[int, float]]:
    """Keyword-oriented TF-IDF retrieval."""
    vectorizer = TfidfVectorizer(analyzer="word", ngram_range=(1, 2))
    vectors = vectorizer.fit_transform(DOCUMENTS)
    query_vector = vectorizer.transform([query])
    scores = cosine_similarity(query_vector, vectors).flatten()
    ranked = scores.argsort()[::-1][:top_k]
    return [(int(i), float(scores[i])) for i in ranked]


def dense_search(query: str, top_k: int = 5) -> list[tuple[int, float]]:
    """
    Semantic-style retrieval stand-in.

    Uses character n-grams to behave differently from sparse search
    so the hybrid merge is visible in the demo.
    """
    vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(3, 5))
    vectors = vectorizer.fit_transform(DOCUMENTS)
    query_vector = vectorizer.transform([query])
    scores = cosine_similarity(query_vector, vectors).flatten()
    ranked = scores.argsort()[::-1][:top_k]
    return [(int(i), float(scores[i])) for i in ranked]


def reciprocal_rank_fusion(
    ranked_lists: list[list[tuple[int, float]]],
    k: int = 60,
) -> list[tuple[int, float]]:
    """
    Merges multiple ranked lists using RRF: score = sum(1 / (k + rank)).
    """
    fused_scores: dict[int, float] = defaultdict(float)

    for ranked in ranked_lists:
        for rank, (doc_id, _) in enumerate(ranked, start=1):
            fused_scores[doc_id] += 1.0 / (k + rank)

    return sorted(fused_scores.items(), key=lambda x: x[1], reverse=True)


def hybrid_search(query: str, top_k: int = 3) -> list[dict]:
    sparse = sparse_search(query, top_k=len(DOCUMENTS))
    dense = dense_search(query, top_k=len(DOCUMENTS))
    fused = reciprocal_rank_fusion([sparse, dense])[:top_k]

    return [
        {
            "text": DOCUMENTS[doc_id],
            "rrf_score": score,
            "sparse_rank": next((r for r, (i, _) in enumerate(sparse, 1) if i == doc_id), None),
            "dense_rank": next((r for r, (i, _) in enumerate(dense, 1) if i == doc_id), None),
        }
        for doc_id, score in fused
    ]


if __name__ == "__main__":
    queries = [
        "How many vacation days do employees get?",
        "What does error code VPN-401 mean?",
    ]

    for question in queries:
        print(f"Question: {question}\n")
        for rank, hit in enumerate(hybrid_search(question), start=1):
            print(f"  Rank {rank} (rrf={hit['rrf_score']:.4f}, sparse=#{hit['sparse_rank']}, dense=#{hit['dense_rank']})")
            print(f"    {hit['text']}")
        print()
