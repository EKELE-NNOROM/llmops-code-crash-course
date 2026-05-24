"""
01_traditional_data_engineering_layer.py

Purpose:
This file demonstrates why traditional data engineering still matters in LLMOps.

LLMs are useful for reasoning and natural language interaction, but trusted metrics,
curated datasets, schema validation, and reproducible transformations should still be
handled by deterministic data engineering systems.

In real life, this could be Spark, dbt, BigQuery, Snowflake, Databricks, or Airflow.
Here, we use pandas to keep the example simple.
"""

import pandas as pd


def load_raw_claims() -> pd.DataFrame:
    """
    Simulates raw structured operational data.

    In production, this could come from:
    - BigQuery
    - Snowflake
    - Kafka/Pub/Sub
    - APIs
    - Transactional databases
    """
    return pd.DataFrame(
        [
            {"province": "Ontario", "claims": 1200, "revenue": 95000},
            {"province": "Manitoba", "claims": 430, "revenue": 31000},
            {"province": "Nova Scotia", "claims": 250, "revenue": 18000},
        ]
    )


def create_gold_metrics(raw_df: pd.DataFrame) -> pd.DataFrame:
    """
    Creates a trusted analytics-ready dataset.

    This is the kind of curated output that an LLM should query or retrieve from,
    instead of inventing numbers.
    """
    df = raw_df.copy()
    df["revenue_per_claim"] = df["revenue"] / df["claims"]
    return df


if __name__ == "__main__":
    raw = load_raw_claims()
    gold = create_gold_metrics(raw)

    print("Trusted Gold Metrics:")
    print(gold)
