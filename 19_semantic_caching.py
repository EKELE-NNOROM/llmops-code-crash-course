"""
19_semantic_caching.py

Purpose:
Demonstrates semantic caching for LLM applications.

Why semantic caching matters:
- Many user questions are paraphrases of earlier ones.
- Exact-match caches miss similar queries.
- Semantic caches return prior answers when a new query is close enough
  in embedding space, saving latency and cost.

Flow:
1. Embed the incoming query.
2. Compare to cached query embeddings.
3. On cache hit (similarity above threshold), return stored response.
4. On miss, call the LLM and store (query embedding, response).

This example uses TF-IDF vectors as a lightweight embedding stand-in.
"""

from dataclasses import dataclass

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


@dataclass
class CacheEntry:
    query: str
    response: str
    vector: object


class SemanticCache:
    def __init__(self, similarity_threshold: float = 0.75):
        self.threshold = similarity_threshold
        self.entries: list[CacheEntry] = []
        self.vectorizer = TfidfVectorizer()

    def _fit_vectorizer(self, texts: list[str]):
        return self.vectorizer.fit_transform(texts)

    def lookup(self, query: str) -> str | None:
        if not self.entries:
            return None

        corpus = [entry.query for entry in self.entries] + [query]
        vectors = self._fit_vectorizer(corpus)
        query_vector = vectors[-1]
        cached_vectors = vectors[:-1]

        scores = cosine_similarity(query_vector, cached_vectors).flatten()
        best_idx = int(scores.argmax())
        best_score = float(scores[best_idx])

        if best_score >= self.threshold:
            return self.entries[best_idx].response
        return None

    def store(self, query: str, response: str):
        vectors = self._fit_vectorizer([query])
        self.entries.append(CacheEntry(query=query, response=response, vector=vectors[0]))


def mock_llm(query: str) -> str:
    if "vacation" in query.lower():
        return "Employees receive 15 vacation days per year after probation."
    return "I do not know based on the available information."


def answer_with_semantic_cache(cache: SemanticCache, query: str) -> tuple[str, bool]:
    """
    Returns (answer, cache_hit).
    """
    cached = cache.lookup(query)
    if cached is not None:
        return cached, True

    response = mock_llm(query)
    cache.store(query, response)
    return response, False


if __name__ == "__main__":
    cache = SemanticCache(similarity_threshold=0.5)

    queries = [
        "How many vacation days do employees get?",
        "What is the annual PTO allowance for staff?",
        "Do meal expenses need approval?",
    ]

    for q in queries:
        answer, hit = answer_with_semantic_cache(cache, q)
        print(f"Query: {q}")
        print(f"Cache hit: {hit}")
        print(f"Answer: {answer}\n")
