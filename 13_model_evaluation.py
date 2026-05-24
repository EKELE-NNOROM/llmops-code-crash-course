"""
13_model_evaluation.py

Purpose:
Demonstrates basic model evaluation.

Model evaluation measures whether the LLM system is accurate, grounded, helpful,
safe, and cost-effective.

In real life, evaluation can include:
- human review
- LLM-as-judge
- golden datasets
- RAG evaluation frameworks like Ragas or DeepEval
"""


EVAL_CASES = [
    {
        "question": "How many vacation days do employees get?",
        "expected_answer_contains": "15 vacation days",
        "actual_answer": "Employees receive 15 vacation days per year.",
    },
    {
        "question": "Do meals over $50 need approval?",
        "expected_answer_contains": "manager approval",
        "actual_answer": "Meal expenses above $50 require manager approval.",
    },
]


def contains_expected_answer(actual: str, expected_substring: str) -> bool:
    """
    Simple correctness check.

    Production evaluation may use semantic similarity or LLM-as-judge.
    """
    return expected_substring.lower() in actual.lower()


def run_evaluation():
    passed = 0

    for case in EVAL_CASES:
        if contains_expected_answer(
            case["actual_answer"],
            case["expected_answer_contains"]
        ):
            passed += 1

    score = passed / len(EVAL_CASES)
    print(f"Model evaluation score: {score:.2%}")


if __name__ == "__main__":
    run_evaluation()
