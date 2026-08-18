# Databricks notebook source
# Fine-tunes a three-class DistilBERT sentiment model and registers it with MLflow.

# COMMAND ----------

# MAGIC %pip install -U transformers datasets scikit-learn mlflow

# COMMAND ----------

import os
import numpy as np
import mlflow
import mlflow.pytorch
from pyspark.sql import functions as F
from datasets import Dataset
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)

TRAINING_TABLE = os.environ.get(
    "TRAINING_TABLE", "portfolio.community.chat_messages_training"
)
MODEL_NAME = os.environ.get("MLFLOW_MODEL_NAME", "community_sentiment_distilbert")
MAX_PER_LABEL = int(os.environ.get("MAX_PER_LABEL", "1000"))
LABEL_TO_ID = {"Neutral": 0, "Positive": 1, "Negative": 2}
ID_TO_LABEL = {value: key for key, value in LABEL_TO_ID.items()}

# COMMAND ----------

source = spark.read.table(TRAINING_TABLE).select("text", "sentiment")
parts = [
    source.filter(source.sentiment == label).limit(MAX_PER_LABEL)
    for label in LABEL_TO_ID
]
balanced = parts[0].unionByName(parts[1]).unionByName(parts[2]).orderBy(F.rand())
data = balanced.toPandas().dropna()
data["label"] = data["sentiment"].map(LABEL_TO_ID)

train_texts, eval_texts, train_labels, eval_labels = train_test_split(
    data["text"].tolist(),
    data["label"].tolist(),
    test_size=0.30,
    random_state=42,
    stratify=data["label"],
)

tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
train_tokens = tokenizer(train_texts, truncation=True, padding=True, max_length=128)
eval_tokens = tokenizer(eval_texts, truncation=True, padding=True, max_length=128)
train_dataset = Dataset.from_dict({**train_tokens, "labels": train_labels})
eval_dataset = Dataset.from_dict({**eval_tokens, "labels": eval_labels})

model = AutoModelForSequenceClassification.from_pretrained(
    "distilbert-base-uncased",
    num_labels=3,
    label2id=LABEL_TO_ID,
    id2label=ID_TO_LABEL,
)


def compute_metrics(prediction):
    labels = prediction.label_ids
    predictions = np.argmax(prediction.predictions, axis=1)
    return {
        "accuracy": accuracy_score(labels, predictions),
        "weighted_f1": f1_score(labels, predictions, average="weighted"),
    }


training_args = TrainingArguments(
    output_dir="/tmp/community-sentiment",
    evaluation_strategy="epoch",
    save_strategy="epoch",
    learning_rate=2e-5,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    num_train_epochs=3,
    weight_decay=0.01,
    load_best_model_at_end=True,
    metric_for_best_model="weighted_f1",
    report_to=[],
)
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,
    tokenizer=tokenizer,
    compute_metrics=compute_metrics,
)

# COMMAND ----------

with mlflow.start_run() as run:
    trainer.train()
    metrics = trainer.evaluate()
    mlflow.log_metrics({key: float(value) for key, value in metrics.items() if isinstance(value, (int, float))})
    model_info = mlflow.pytorch.log_model(trainer.model, artifact_path="sentiment-model")
    registered = mlflow.register_model(model_info.model_uri, MODEL_NAME)

print({"run_id": run.info.run_id, "model": MODEL_NAME, "version": registered.version})
