"""
05_embeddings.py

Purpose:
Shows the idea behind embeddings.

Embeddings convert text into numeric vectors so similar meanings can be compared.
In production, you would use models such as:
- OpenAI text-embedding models
- Cohere embeddings
- BGE embeddings
- Vertex AI embeddings

Here, we use scikit-learn TF-IDF as a local stand-in so the example runs offline.
"""

from sklearn.feature_extraction.text import TfidfVectorizer


def create_embeddings(texts: list[str]):
    """
    Converts text into numeric vectors.

    TF-IDF is not the same as modern neural embeddings, but it helps demonstrate
    the storage/retrieval concept without external APIs.
    """
    vectorizer = TfidfVectorizer()
    vectors = vectorizer.fit_transform(texts)
    return vectorizer, vectors


if __name__ == "__main__":
    texts = [
        "Employees receive 15 vacation days.",
        "Expense claims above $50 need approval.",
        "Vacation requests require manager approval.",
    ]

    vectorizer, vectors = create_embeddings(texts)

    print("Vector shape:", vectors.shape)
    print("Vocabulary:", vectorizer.get_feature_names_out())
