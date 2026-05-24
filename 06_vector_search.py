"""
06_vector_search.py

Purpose:
Demonstrates vector search.

Vector search finds the most semantically similar chunks for a user question.
In production, this layer could use:
- Qdrant
- Pinecone
- Weaviate
- Milvus
- Chroma

This local example uses TF-IDF vectors and cosine similarity.
"""

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class SimpleVectorStore:
    """
    Minimal local vector store for learning purposes.
    """

    def __init__(self):
        self.texts = []
        self.vectorizer = TfidfVectorizer()
        self.vectors = None

    def add_texts(self, texts: list[str]):
        self.texts.extend(texts)
        self.vectors = self.vectorizer.fit_transform(self.texts)

    def search(self, query: str, top_k: int = 2):
        query_vector = self.vectorizer.transform([query])
        scores = cosine_similarity(query_vector, self.vectors).flatten()

        ranked_indices = scores.argsort()[::-1][:top_k]

        return [
            {"text": self.texts[i], "score": float(scores[i])}
            for i in ranked_indices
        ]


if __name__ == "__main__":
    store = SimpleVectorStore()
    store.add_texts(
        [
            "Employees receive 15 vacation days per year.",
            "Meal expenses above $50 require manager approval.",
            "VPN setup requires multi-factor authentication.",
        ]
    )

    results = store.search("How many vacation days do employees get?")
    print(results)
