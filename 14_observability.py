"""
14_observability.py

Purpose:
Demonstrates observability for LLMOps.

In production, teams track:
- latency
- token usage
- cost
- retrieval failures
- hallucination rate
- user feedback
- safety blocks

This example uses simple logging, but real systems may use:
- Prometheus/Grafana
- OpenTelemetry
- LangSmith
- Arize
- Datadog
"""

import logging
import time
from dataclasses import dataclass


logging.basicConfig(level=logging.INFO)


@dataclass
class LLMRequestMetrics:
    latency_ms: float
    prompt_tokens: int
    completion_tokens: int
    retrieval_docs: int
    safety_blocked: bool


def estimate_tokens(text: str) -> int:
    """
    Rough token estimate for demonstration.

    Production systems usually use provider-specific tokenizers.
    """
    return max(1, len(text.split()))


def log_llm_request(prompt: str, response: str, retrieval_docs: int, start_time: float):
    latency_ms = (time.time() - start_time) * 1000

    metrics = LLMRequestMetrics(
        latency_ms=latency_ms,
        prompt_tokens=estimate_tokens(prompt),
        completion_tokens=estimate_tokens(response),
        retrieval_docs=retrieval_docs,
        safety_blocked=False,
    )

    logging.info("LLM request metrics: %s", metrics)


if __name__ == "__main__":
    start = time.time()

    prompt = "Use the PTO policy to answer the question."
    response = "Employees receive 15 vacation days per year."

    log_llm_request(prompt, response, retrieval_docs=1, start_time=start)
