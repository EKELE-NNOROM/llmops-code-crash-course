"""
20_context_pruning.py

Purpose:
Demonstrates context pruning — removing low-value retrieved content
before it is sent to the LLM.

Why pruning matters:
- Retrieval often returns noisy or partially relevant chunks.
- Irrelevant context increases cost and can cause hallucinations.
- Pruning keeps only material that is likely to help answer the question.

This example:
1. Retrieves multiple chunks.
2. Scores each chunk against the query.
3. Drops chunks below a relevance threshold.
4. Builds a lean prompt from what remains.

In production, pruning may also use:
- MaxMarginalRelevance to reduce redundancy
- entity-aware filters
- metadata filters (date, department, access level)
"""

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


CHUNKS = [
    "Employees receive 15 vacation days per year after probation.",
    "The company cafeteria serves lunch from 11:30 to 1:30.",
    "Vacation requests must be submitted two weeks in advance.",
    "The annual company picnic is held in September.",
    "Managers approve vacation based on team capacity.",
]


def retrieve_chunks(question: str, top_k: int = 5) -> list[dict]:
    vectorizer = TfidfVectorizer()
    vectors = vectorizer.fit_transform(CHUNKS)
    query_vector = vectorizer.transform([question])
    scores = cosine_similarity(query_vector, vectors).flatten()
    ranked = scores.argsort()[::-1][:top_k]
    return [{"text": CHUNKS[i], "score": float(scores[i])} for i in ranked]


def prune_context(chunks: list[dict], min_score: float = 0.05) -> list[dict]:
    """
    Removes chunks that are unlikely to help answer the question.
    """
    return [chunk for chunk in chunks if chunk["score"] >= min_score]


def build_pruned_prompt(question: str, chunks: list[dict]) -> str:
    context = "\n".join(chunk["text"] for chunk in chunks)
    return f"""
Use only the context below.

Context:
{context}

Question:
{question}

Answer:
""".strip()


def rag_with_pruning(question: str, min_score: float = 0.05) -> dict:
    retrieved = retrieve_chunks(question)
    pruned = prune_context(retrieved, min_score=min_score)
    prompt = build_pruned_prompt(question, pruned)
    return {
        "retrieved_count": len(retrieved),
        "pruned_count": len(pruned),
        "pruned_chunks": pruned,
        "prompt": prompt,
    }


if __name__ == "__main__":
    question = "How many vacation days do employees get?"
    result = rag_with_pruning(question, min_score=0.05)

    print(f"Question: {question}\n")
    print(f"Retrieved: {result['retrieved_count']} | After pruning: {result['pruned_count']}\n")
    for chunk in result["pruned_chunks"]:
        print(f"  score={chunk['score']:.3f} | {chunk['text']}")
    print("\n--- Pruned prompt ---\n")
    print(result["prompt"])
