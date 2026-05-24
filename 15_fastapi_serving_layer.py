"""
15_fastapi_serving_layer.py

Purpose:
Demonstrates how an LLMOps system is served through an API.

Production systems usually expose endpoints for:
- chat
- retrieval
- evaluation
- feedback
- health checks

Run locally:
    uvicorn 15_fastapi_serving_layer:app --reload
"""

from fastapi import FastAPI
from pydantic import BaseModel


app = FastAPI(title="LLMOps Crash Course API")


class ChatRequest(BaseModel):
    question: str


class ChatResponse(BaseModel):
    answer: str
    citations: list[str]


@app.get("/health")
def health_check():
    """
    Health endpoint used by orchestration systems and load balancers.
    """
    return {"status": "healthy"}


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    """
    Simplified RAG-style chat endpoint.

    In production, this would:
    1. validate input
    2. retrieve context
    3. build prompt
    4. call LLM
    5. apply guardrails
    6. log metrics
    """
    return ChatResponse(
        answer="Employees receive 15 vacation days per year after probation.",
        citations=["policy_001"],
    )
