# Databricks notebook source
# Produces date/topic-level sentiment counts and trend metrics.

# COMMAND ----------

import os
from pyspark.sql import functions as F

SCORED_TABLE = os.environ.get(
    "SCORED_TABLE", "portfolio.community.chat_messages_scored"
)
DAILY_TABLE = os.environ.get(
    "DAILY_TABLE", "portfolio.community.daily_sentiment"
)

scored = spark.read.table(SCORED_TABLE).withColumn("date", F.to_date("timestamp"))
metrics = scored.groupBy("date", "topic").agg(
    F.count(F.when(F.col("predicted_sentiment") == "Positive", True)).alias("positive"),
    F.count(F.when(F.col("predicted_sentiment") == "Neutral", True)).alias("neutral"),
    F.count(F.when(F.col("predicted_sentiment") == "Negative", True)).alias("negative"),
)
metrics = (
    metrics.withColumn("total", F.col("positive") + F.col("neutral") + F.col("negative"))
    .withColumn(
        "positive_negative_ratio",
        F.when(F.col("negative") > 0, F.col("positive") / F.col("negative")),
    )
    .withColumn(
        "net_sentiment",
        F.when(
            F.col("total") > 0,
            (F.col("positive") - F.col("negative")) / F.col("total"),
        ),
    )
)
metrics.write.mode("overwrite").format("delta").saveAsTable(DAILY_TABLE)
print(f"wrote {metrics.count()} aggregates to {DAILY_TABLE}")
