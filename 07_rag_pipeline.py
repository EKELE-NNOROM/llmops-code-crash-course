"""
07_rag_pipeline.py

Purpose:
Demonstrates a simple Retrieval-Augmented Generation pipeline.

RAG flow:
1. User asks a question.
2. System retrieves relevant context.
3. Prompt is constructed with that context.
4. LLM generates a grounded answer.

This example uses a mock LLM response so it can run without external APIs.
"""

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


DOCUMENTS = [
    "Employees receive 15 vacation days per year after probation.",
    "Meal expenses above $50 require manager approval.",
    "VPN access requires multi-factor authentication.",
]


def retrieve_context(question: str, top_k: int = 1) -> list[str]:
    """
    Retrieves the most relevant context for a user question.
    """
    vectorizer = TfidfVectorizer()
    vectors = vectorizer.fit_transform(DOCUMENTS)
    query_vector = vectorizer.transform([question])

    scores = cosine_similarity(query_vector, vectors).flatten()
    top_indices = scores.argsort()[::-1][:top_k]

    return [DOCUMENTS[i] for i in top_indices]


def build_prompt(question: str, context: list[str]) -> str:
    """
    Builds a grounded prompt.

    The instruction 'Use only the context' reduces hallucination risk.
    """
    return f"""
You are an enterprise assistant.
Use only the provided context to answer.

Context:
{chr(10).join(context)}

Question:
{question}

Answer:
"""


def mock_llm(prompt: str) -> str:
    """
    Simulates an LLM response.

    Replace this with a real model call in production.
    """
    if "15 vacation days" in prompt:
        return "Employees receive 15 vacation days per year after probation."
    return "I do not know based on the provided context."


def answer_question(question: str) -> str:
    context = retrieve_context(question)
    prompt = build_prompt(question, context)
    return mock_llm(prompt)


if __name__ == "__main__":
    print(answer_question("How many vacation days do employees get?"))
