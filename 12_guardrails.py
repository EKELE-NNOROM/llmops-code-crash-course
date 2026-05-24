"""
12_guardrails.py

Purpose:
Demonstrates guardrails.

Guardrails are controls that enforce safe, reliable, and governed AI behavior.

Examples:
- require citations
- block PII
- enforce JSON schema
- restrict unsupported answers
- apply RBAC/security filters
"""

from pydantic import BaseModel, ValidationError


class AnswerSchema(BaseModel):
    """
    Enforces structured output.

    In production, structured output helps downstream systems safely consume
    LLM responses.
    """
    answer: str
    citations: list[str]
    confidence: float


def require_citations(response: AnswerSchema) -> None:
    """
    Prevents unsupported answers from being returned.
    """
    if not response.citations:
        raise ValueError("Guardrail failed: answer must include citations.")


def validate_response(payload: dict) -> AnswerSchema:
    """
    Validates model output against schema and citation guardrails.
    """
    response = AnswerSchema(**payload)
    require_citations(response)
    return response


if __name__ == "__main__":
    model_output = {
        "answer": "Employees receive 15 vacation days per year.",
        "citations": ["policy_001"],
        "confidence": 0.91,
    }

    try:
        validated = validate_response(model_output)
        print(validated)
    except (ValidationError, ValueError) as error:
        print("Guardrail error:", error)
