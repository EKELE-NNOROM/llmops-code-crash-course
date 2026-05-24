"""
03_medallion_architecture.py

Purpose:
Shows the Bronze/Silver/Gold pattern for AI-ready data.

Bronze:
- Raw ingested data
- Minimal transformation

Silver:
- Cleaned and standardized data

Gold:
- Business-ready or AI-ready semantic data

In LLMOps, the Gold layer often feeds RAG, semantic search, evaluation datasets,
or AI agents.
"""

import pandas as pd


def bronze_layer() -> pd.DataFrame:
    """Raw document records."""
    return pd.DataFrame(
        [
            {"doc_id": "1", "title": " PTO Policy ", "text": " Employees get 15 days. "},
            {"doc_id": "2", "title": "Expense Policy", "text": "Meals over $50 need approval."},
        ]
    )


def silver_layer(bronze_df: pd.DataFrame) -> pd.DataFrame:
    """Clean and standardize raw records."""
    df = bronze_df.copy()
    df["title"] = df["title"].str.strip()
    df["text"] = df["text"].str.strip()
    df["text_length"] = df["text"].str.len()
    return df


def gold_layer(silver_df: pd.DataFrame) -> pd.DataFrame:
    """Create AI-ready records with useful metadata."""
    df = silver_df.copy()
    df["retrieval_text"] = df["title"] + "\n" + df["text"]
    df["domain"] = df["title"].str.split().str[0].str.lower()
    return df[["doc_id", "domain", "retrieval_text"]]


if __name__ == "__main__":
    bronze = bronze_layer()
    silver = silver_layer(bronze)
    gold = gold_layer(silver)

    print("Gold Layer:")
    print(gold)
