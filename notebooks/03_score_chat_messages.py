# Databricks notebook source
# Scores chat messages with the latest registered model in bounded batches.

# COMMAND ----------

# MAGIC %pip install -U transformers mlflow

# COMMAND ----------

import os
import gc
import pandas as pd
import torch
import mlflow.pytorch
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoTokenizer

SOURCE_TABLE = os.environ.get("SOURCE_TABLE", "portfolio.community.chat_messages")
SCORED_TABLE = os.environ.get(
    "SCORED_TABLE", "portfolio.community.chat_messages_scored"
)
MODEL_NAME = os.environ.get("MLFLOW_MODEL_NAME", "community_sentiment_distilbert")
CHUNK_SIZE = int(os.environ.get("CHUNK_SIZE", "500"))
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "32"))

model = mlflow.pytorch.load_model(f"models:/{MODEL_NAME}/latest")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
model.eval()
tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
id_to_label = {0: "Neutral", 1: "Positive", 2: "Negative"}

pdf = spark.read.table(SOURCE_TABLE).select(
    "message_id", "text", "timestamp", "topic"
).toPandas()
if pdf.empty:
    dbutils.notebook.exit("NO_MESSAGES")
outputs = []

for start in range(0, len(pdf), CHUNK_SIZE):
    chunk = pdf.iloc[start : start + CHUNK_SIZE].copy()
    encoded = tokenizer(
        chunk["text"].tolist(),
        truncation=True,
        padding=True,
        max_length=128,
        return_tensors="pt",
    )
    dataset = TensorDataset(encoded["input_ids"], encoded["attention_mask"])
    loader = DataLoader(dataset, batch_size=BATCH_SIZE)
    predictions = []
    for input_ids, attention_mask in loader:
        with torch.no_grad():
            result = model(
                input_ids=input_ids.to(device),
                attention_mask=attention_mask.to(device),
            )
        predictions.extend(torch.argmax(result.logits, dim=-1).cpu().tolist())
    chunk["predicted_sentiment"] = [id_to_label[value] for value in predictions]
    outputs.append(chunk)
    del encoded, dataset, loader
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

scored = pd.concat(outputs, ignore_index=True) if outputs else pd.DataFrame()
spark.createDataFrame(scored).write.mode("overwrite").format("delta").saveAsTable(SCORED_TABLE)
print(f"wrote {len(scored)} scored messages to {SCORED_TABLE}")
