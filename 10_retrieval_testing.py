"""
10_retrieval_testing.py

Purpose:
Demonstrates retrieval testing for RAG.

Retrieval testing checks whether the correct document/chunk is returned for
known questions.

This is usually automated using a golden dataset:
- question
- expected document/chunk
"""

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


DOCUMENTS = {
    "pto_policy": "Employees receive 15 vacation days per year.",
    "expense_policy": "Meal expenses above $50 require manager approval.",
    "security_policy": "VPN access requires multi-factor authentication.",
}


GOLDEN_TESTS = [
    {
        "question": "How many vacation days do employees get?",
        "expected_doc_id": "pto_policy",
    },
    {
        "question": "What expenses need approval?",
        "expected_doc_id": "expense_policy",
    },
]


def retrieve_doc_id(question: str) -> str:
    doc_ids = list(DOCUMENTS.keys())
    texts = list(DOCUMENTS.values())

    vectorizer = TfidfVectorizer()
    vectors = vectorizer.fit_transform(texts)
    query_vector = vectorizer.transform([question])

    scores = cosine_similarity(query_vector, vectors).flatten()
    best_index = scores.argmax()

    return doc_ids[best_index]


def run_retrieval_tests():
    passed = 0

    for test in GOLDEN_TESTS:
        predicted_doc_id = retrieve_doc_id(test["question"])
        if predicted_doc_id == test["expected_doc_id"]:
            passed += 1
        else:
            print(
                f"FAILED: {test['question']} "
                f"expected={test['expected_doc_id']} actual={predicted_doc_id}"
            )

    print(f"Retrieval accuracy: {passed}/{len(GOLDEN_TESTS)}")


if __name__ == "__main__":
    run_retrieval_tests()
