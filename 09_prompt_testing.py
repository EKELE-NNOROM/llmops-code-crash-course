"""
09_prompt_testing.py

Purpose:
Demonstrates automated prompt testing.

Prompt testing checks whether changes to prompts break expected behavior.
This is usually automated in CI/CD.

In real LLMOps:
- Developers maintain test cases.
- CI runs prompt tests.
- Human review is used for high-risk changes.
"""


def mock_llm_response(question: str) -> str:
    """
    Mock response for test demonstration.
    """
    if "vacation" in question.lower():
        return "Employees receive 15 vacation days per year."
    return "I do not know."


def test_vacation_prompt_response():
    """
    Validates that the model gives the expected answer shape.

    In production, this could check:
    - JSON validity
    - required citations
    - refusal behavior
    - tone
    - accuracy against expected answer
    """
    response = mock_llm_response("How many vacation days do employees get?")

    assert "15 vacation days" in response
    assert "I do not know" not in response


if __name__ == "__main__":
    test_vacation_prompt_response()
    print("Prompt test passed.")
