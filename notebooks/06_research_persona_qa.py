# Databricks notebook source
# Clearly labeled persona simulation for product-research discussions.

# COMMAND ----------

import os
from pyspark.sql import functions as F

PERSONAS_TABLE = os.environ.get(
    "PERSONAS_TABLE", "portfolio.community.persona_cards"
)
PERSONA_MODEL = os.environ.get("PERSONA_MODEL", "your-chat-model-endpoint")


def ask_research_persona(persona_name_or_cluster, question: str) -> str:
    if not question.strip():
        raise ValueError("question must not be empty")
    personas = spark.table(PERSONAS_TABLE)
    if isinstance(persona_name_or_cluster, int):
        rows = personas.filter(F.col("cluster") == persona_name_or_cluster).limit(1).collect()
    else:
        rows = personas.filter(F.col("name") == persona_name_or_cluster).limit(1).collect()
    if not rows:
        raise ValueError(f"persona not found: {persona_name_or_cluster}")
    persona = rows[0].asDict()
    prompt = f"""
You are simulating a model-generated aggregate research persona, not a real user.
Use only the supplied cluster summary. Do not infer sensitive attributes, present the answer
as measured research, or recommend manipulative targeting.

PERSONA: {persona['name']}
SUMMARY: {persona['one_liner']}
COMMUNICATION STYLE: {persona['communication_style']}
FEATURE PREFERENCES: {persona.get('feature_preferences') or []}
SUPPORT NEEDS: {persona.get('support_needs') or []}

QUESTION: {question}

Return a short hypothetical reaction, then list two assumptions a human researcher should validate.
"""
    return spark.sql("SELECT ai_query(?, ?) AS answer", [PERSONA_MODEL, prompt]).collect()[0]["answer"]


spark.table(PERSONAS_TABLE).select("cluster", "name", "one_liner").show(truncate=False)
