"""
18_prompt_compression.py

Purpose:
Demonstrates prompt compression — shrinking context before it enters the LLM.

Why compression matters:
- Retrieved context can be long and redundant.
- Smaller prompts cost less and fit context windows.
- Compression keeps the most query-relevant information.

This example uses extractive compression:
score each sentence against the query and keep the top sentences
up to a token budget.

In production, compression may also use:
- LLMLingua / similar token-pruning tools
- abstractive compression models
- structured field extraction instead of raw text
"""

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


LONG_CONTEXT = """
Employees receive 15 vacation days per year after probation.
Vacation requests must be submitted at least two weeks in advance.
Managers approve requests based on team capacity.
Meal expenses above $50 require manager approval.
Receipts must be uploaded within 30 days.
VPN access requires multi-factor authentication.
Remote workers may expense home internet up to $75 monthly.
"""


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in text.split(".") if s.strip()]


def score_sentences(question: str, sentences: list[str]) -> list[tuple[str, float]]:
    vectorizer = TfidfVectorizer()
    vectors = vectorizer.fit_transform(sentences + [question])
    query_vector = vectors[-1]
    sentence_vectors = vectors[:-1]
    scores = cosine_similarity(query_vector, sentence_vectors).flatten()
    return list(zip(sentences, scores))


def compress_context(
    question: str,
    context: str,
    max_sentences: int = 2,
    min_score: float = 0.0,
) -> str:
    """
    Keeps only the most relevant sentences for the query.
    """
    sentences = split_sentences(context)
    ranked = sorted(score_sentences(question, sentences), key=lambda x: x[1], reverse=True)

    selected = [
        sentence
        for sentence, score in ranked[:max_sentences]
        if score >= min_score
    ]
    return ". ".join(selected) + ("." if selected else "")


def build_compressed_prompt(question: str, context: str) -> str:
    compressed = compress_context(question, context, max_sentences=2)
    return f"""
Use only the context below.

Context:
{compressed}

Question:
{question}

Answer:
""".strip()


if __name__ == "__main__":
    question = "How many vacation days do employees get?"
    compressed = compress_context(question, LONG_CONTEXT)
    prompt = build_compressed_prompt(question, LONG_CONTEXT)

    print("Original sentence count:", len(split_sentences(LONG_CONTEXT)))
    print("Compressed context:\n", compressed)
    print("\n--- Compressed prompt ---\n")
    print(prompt)
