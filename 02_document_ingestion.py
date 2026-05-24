"""
02_document_ingestion.py

Purpose:
Demonstrates the document ingestion step in an LLMOps/RAG pipeline.

In real systems, documents may come from:
- PDFs
- SharePoint
- Confluence
- Google Drive
- S3/GCS
- Databases
- API exports

This example simulates ingestion and attaches metadata, which is critical for
governance, filtering, citations, and auditability.
"""

from dataclasses import dataclass
from datetime import datetime


@dataclass
class Document:
    document_id: str
    title: str
    source: str
    text: str
    ingested_at: str


def ingest_documents() -> list[Document]:
    """
    Simulates ingestion from enterprise document sources.
    """
    now = datetime.utcnow().isoformat()

    return [
        Document(
            document_id="policy_001",
            title="Vacation Policy",
            source="hr_knowledge_base",
            text="Employees receive 15 vacation days per year after probation.",
            ingested_at=now,
        ),
        Document(
            document_id="policy_002",
            title="Expense Policy",
            source="finance_knowledge_base",
            text="Meal expenses above $50 require manager approval.",
            ingested_at=now,
        ),
    ]


if __name__ == "__main__":
    docs = ingest_documents()
    for doc in docs:
        print(doc)
