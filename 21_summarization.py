"""
21_summarization.py

Purpose:
Demonstrates summarization as a context-management technique in LLMOps.

Why summarization matters:
- Long documents exceed context windows.
- RAG may retrieve many chunks; summarizing merges them into a digest.
- Conversation history is often summarized to preserve continuity cheaply.

This example shows two patterns:
1. Extractive summary — keep the highest-scoring sentences.
2. Mock abstractive summary — simulates an LLM condensing multiple chunks.

In production, summarization may use:
- map-reduce over chunks
- hierarchical summarization for books or tickets
- rolling summaries in chat applications
"""

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


CHUNKS = [
    "Employees receive 15 vacation days per year after probation.",
    "Vacation requests must be submitted at least two weeks in advance.",
    "Managers approve or reject requests based on team capacity.",
    "Unused vacation may roll over up to five days into the next year.",
    "Employees on leave of absence do not accrue vacation during that period.",
]


def extractive_summarize(texts: list[str], max_sentences: int = 2) -> str:
    """
    Picks the most central sentences across all chunks (no query required).
    """
    vectorizer = TfidfVectorizer()
    vectors = vectorizer.fit_transform(texts)
    centrality = cosine_similarity(vectors).mean(axis=1)

    ranked_indices = centrality.argsort()[::-1][:max_sentences]
    ranked_indices = sorted(ranked_indices)
    return " ".join(texts[i] for i in ranked_indices)


def query_focused_summarize(question: str, texts: list[str], max_sentences: int = 2) -> str:
    """
    Summarizes chunks with respect to a user question (useful before RAG answering).
    """
    vectorizer = TfidfVectorizer()
    vectors = vectorizer.fit_transform(texts + [question])
    query_vector = vectors[-1]
    chunk_vectors = vectors[:-1]
    scores = cosine_similarity(query_vector, chunk_vectors).flatten()

    top_indices = scores.argsort()[::-1][:max_sentences]
    top_indices = sorted(top_indices)
    return " ".join(texts[i] for i in top_indices)


def mock_abstractive_summarize(texts: list[str]) -> str:
    """
    Simulates an LLM producing a short abstract summary.
    """
    joined = " ".join(texts).lower()
    if "vacation" in joined:
        return (
            "Employees get 15 vacation days after probation, must request "
            "two weeks ahead, and managers approve based on capacity; limited rollover applies."
        )
    return "Summary unavailable for this content."


def build_rag_prompt_with_summary(question: str, chunks: list[str]) -> str:
    summary = query_focused_summarize(question, chunks)
    return f"""
Use only the summary below.

Summary:
{summary}

Question:
{question}

Answer:
""".strip()


if __name__ == "__main__":
    question = "How does the vacation policy work?"

    print("--- Extractive (query-agnostic) ---")
    print(extractive_summarize(CHUNKS, max_sentences=2))
    print()

    print("--- Query-focused extractive ---")
    print(query_focused_summarize(question, CHUNKS, max_sentences=2))
    print()

    print("--- Mock abstractive ---")
    print(mock_abstractive_summarize(CHUNKS))
    print()

    print("--- RAG prompt with summary ---")
    print(build_rag_prompt_with_summary(question, CHUNKS))
