"""
08_prompt_engineering.py

Purpose:
Shows prompt engineering patterns used in production LLM apps.

Good prompts usually include:
- role
- task
- constraints
- context
- output format
- refusal behavior

In production, prompts are often versioned like code.
"""

from string import Template


SYSTEM_PROMPT_TEMPLATE = Template("""
You are a trusted enterprise AI assistant.

Rules:
1. Use only the provided context.
2. If the answer is not in the context, say "I do not know."
3. Do not invent policies, numbers, or citations.
4. Return a concise answer.

Context:
$context

User Question:
$question
""")


def build_enterprise_prompt(context: str, question: str) -> str:
    """
    Creates a reusable prompt from a template.
    """
    return SYSTEM_PROMPT_TEMPLATE.substitute(
        context=context,
        question=question
    )


if __name__ == "__main__":
    prompt = build_enterprise_prompt(
        context="Employees receive 15 vacation days per year.",
        question="How much vacation do employees get?"
    )

    print(prompt)
