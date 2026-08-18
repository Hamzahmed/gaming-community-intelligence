# Databricks notebook source
# Reads community chat from MongoDB and writes a normalized Delta source table.

# COMMAND ----------

import os
from pyspark.sql import functions as F

MONGODB_URI = os.environ.get("MONGODB_URI")
if not MONGODB_URI:
    MONGODB_URI = dbutils.secrets.get(scope="community", key="mongodb-uri")

MONGODB_DATABASE = os.environ.get("MONGODB_DATABASE", "community")
MONGODB_COLLECTION = os.environ.get("MONGODB_COLLECTION", "chat_messages")
SOURCE_TABLE = os.environ.get("SOURCE_TABLE", "portfolio.community.chat_messages")

raw = (
    spark.read.format("mongodb")
    .option("spark.mongodb.read.connection.uri", MONGODB_URI)
    .option("database", MONGODB_DATABASE)
    .option("collection", MONGODB_COLLECTION)
    .load()
)

columns = set(raw.columns)

def optional(name: str, data_type: str):
    return F.col(name).cast(data_type) if name in columns else F.lit(None).cast(data_type)

messages = (
    raw.select(
        F.col("_id").cast("string").alias("message_id"),
        optional("senderId", "string").alias("user_id"),
        optional("channel", "string").alias("channel"),
        F.col("text").cast("string").alias("text"),
        F.col("timestamp").cast("timestamp").alias("timestamp"),
        optional("topic", "string").alias("topic"),
        optional("game", "string").alias("game"),
        optional("senderRole", "string").alias("role"),
        optional("senderXp", "double").alias("xp"),
        optional("rank", "double").alias("rank"),
    )
    .filter("text is not null and timestamp is not null")
)

messages.write.mode("overwrite").format("delta").saveAsTable(SOURCE_TABLE)
print(f"wrote {messages.count()} messages to {SOURCE_TABLE}")
