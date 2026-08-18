# Databricks notebook source
# Builds aggregate community personas from cleaned chat messages.

# COMMAND ----------

# MAGIC %pip install -U scikit-learn pandas

# COMMAND ----------

import json
import os
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from pyspark.sql import functions as F
from pyspark.sql.window import Window
from pyspark.sql.types import ArrayType, DoubleType, StringType, StructField, StructType

SOURCE_TABLE = os.environ.get("SOURCE_TABLE", "portfolio.community.chat_messages")
OUTPUT_SCHEMA = os.environ.get("PERSONA_OUTPUT_SCHEMA", "portfolio.community")
VIBES_TABLE = os.environ.get("VIBES_TABLE", f"{OUTPUT_SCHEMA}.user_vibes")
CLUSTERS_TABLE = os.environ.get("CLUSTERS_TABLE", f"{OUTPUT_SCHEMA}.user_clusters")
PERSONAS_TABLE = os.environ.get("PERSONAS_TABLE", f"{OUTPUT_SCHEMA}.persona_cards")
VIBE_MODEL = os.environ.get("VIBE_MODEL", "your-chat-model-endpoint")
EMBEDDING_MODEL = os.environ.get("EMBEDDING_MODEL", "your-embedding-endpoint")
PERSONA_MODEL = os.environ.get("PERSONA_MODEL", "your-chat-model-endpoint")
MIN_MESSAGES_PER_USER = int(os.environ.get("MIN_MESSAGES_PER_USER", "5"))
MAX_MESSAGES_PER_USER = int(os.environ.get("MAX_MESSAGES_PER_USER", "30"))
MAX_USERS = int(os.environ.get("MAX_USERS", "5000"))
REQUESTED_CLUSTERS = int(os.environ.get("N_CLUSTERS", "10"))
MIN_CLUSTER_SIZE = int(os.environ.get("MIN_CLUSTER_SIZE", "5"))
RANDOM_SEED = int(os.environ.get("RANDOM_SEED", "42"))

try:
    PERSONA_SALT = dbutils.secrets.get(
        scope=os.environ.get("PERSONA_SALT_SECRET_SCOPE", "community"),
        key=os.environ.get("PERSONA_SALT_SECRET_KEY", "persona-hmac-salt"),
    )
except Exception as exc:
    raise RuntimeError("Configure a non-public persona pseudonymization salt") from exc

spark.sql(f"CREATE SCHEMA IF NOT EXISTS {OUTPUT_SCHEMA}")

# COMMAND ----------

raw = spark.table(SOURCE_TABLE)
clean = (
    raw.filter(F.col("text").isNotNull())
    .filter(F.col("user_id").isNotNull())
    .filter(F.length("text") >= 2)
    .withColumn(
        "text_clean",
        F.regexp_replace(
            F.regexp_replace(
                F.regexp_replace(
                    F.regexp_replace(
                        F.col("text"),
                        r"[\w.+'-]+@[\w.-]+\.[A-Za-z]{2,}",
                        "[EMAIL]",
                    ),
                    r"https?://\S+|www\.\S+",
                    "[URL]",
                ),
                r"(?<!\w)(?:\+?\d[\d\s().-]{8,}\d)(?!\w)",
                "[PHONE]",
            ),
            r"\b\d{10,}\b",
            "[NUMBER]",
        ),
    )
    .withColumn(
        "user_key",
        F.substring(F.sha2(F.concat_ws(":", F.lit(PERSONA_SALT), F.col("user_id")), 256), 1, 16),
    )
    .filter(F.col("user_key").isNotNull())
)

window = Window.partitionBy("user_key").orderBy(F.desc("timestamp"), F.desc("message_id"))
recent = clean.withColumn("message_rank", F.row_number().over(window)).filter(
    F.col("message_rank") <= MAX_MESSAGES_PER_USER
)

bundles = (
    recent.groupBy("user_key")
    .agg(
        F.count("*").alias("messages_sampled"),
        F.sort_array(
            F.collect_list(F.struct(F.col("timestamp"), F.col("text_clean"))), asc=False
        ).alias("message_structs"),
        F.array_sort(F.collect_set("topic")).alias("topics"),
        F.array_sort(F.collect_set("channel")).alias("channels"),
        F.array_sort(F.collect_set("game")).alias("games"),
    )
    .withColumn("messages", F.expr("transform(message_structs, x -> x.text_clean)"))
    .drop("message_structs")
)
counts = clean.groupBy("user_key").agg(F.count("*").alias("total_messages"))
active = (
    bundles.join(counts, "user_key")
    .filter(F.col("total_messages") >= MIN_MESSAGES_PER_USER)
    .orderBy(F.desc("total_messages"), F.asc("user_key"))
    .limit(MAX_USERS)
    .withColumn("message_bundle", F.concat_ws(" ||| ", "messages"))
)
active.createOrReplaceTempView("active_users_tmp")

# COMMAND ----------

spark.sql(f"""
CREATE OR REPLACE TABLE {VIBES_TABLE} AS
SELECT
  user_key,
  total_messages,
  topics,
  channels,
  games,
  ai_query(
    '{VIBE_MODEL}',
    CONCAT(
      'Summarize an anonymous gaming-community member in 2-3 sentences for product research. ',
      'Describe communication style, recurring product topics, and whether they usually report ',
      'friction, ask questions, help others, or celebrate improvements. Do not infer age, gender, ',
      'income, health, identity, deposit behavior, or other sensitive traits. Do not quote a username.\\n\\n',
      'TOPICS: ', COALESCE(CONCAT_WS(', ', topics), 'none'), '\\n',
      'CHANNELS: ', COALESCE(CONCAT_WS(', ', channels), 'none'), '\\n',
      'GAMES: ', COALESCE(CONCAT_WS(', ', games), 'none'), '\\n',
      'RECENT MESSAGES: ', message_bundle
    )
  ) AS community_summary
FROM active_users_tmp
""")

spark.sql(f"""
CREATE OR REPLACE TABLE {VIBES_TABLE}_embedded AS
SELECT *, ai_query('{EMBEDDING_MODEL}', community_summary) AS embedding
FROM {VIBES_TABLE}
WHERE community_summary IS NOT NULL
""")

# COMMAND ----------

pdf = spark.table(f"{VIBES_TABLE}_embedded").toPandas()
if pdf.empty:
    dbutils.notebook.exit("NO_ACTIVE_USERS")


def normalize_embedding(value):
    if isinstance(value, str):
        value = json.loads(value)
    vector = np.asarray(value, dtype=np.float32)
    if vector.ndim != 1 or not vector.size or not np.all(np.isfinite(vector)):
        raise ValueError("invalid embedding")
    return vector


embeddings = np.vstack([normalize_embedding(value) for value in pdf["embedding"]])
n_clusters = min(max(1, REQUESTED_CLUSTERS), len(pdf))
if n_clusters == 1:
    labels = np.zeros(len(pdf), dtype=int)
else:
    labels = KMeans(n_clusters=n_clusters, random_state=RANDOM_SEED, n_init=10).fit_predict(embeddings)

components = min(2, embeddings.shape[0], embeddings.shape[1])
coords = PCA(n_components=components, random_state=RANDOM_SEED).fit_transform(embeddings)
if components == 1:
    coords = np.column_stack([coords[:, 0], np.zeros(len(coords))])

pdf["cluster"] = labels.astype(int)
pdf["pca_x"] = coords[:, 0]
pdf["pca_y"] = coords[:, 1]
cluster_sizes = pdf.groupby("cluster")["user_key"].transform("count")
pdf = pdf[cluster_sizes >= MIN_CLUSTER_SIZE].copy()
if pdf.empty:
    raise RuntimeError(
        "Every cluster is below MIN_CLUSTER_SIZE; reduce N_CLUSTERS or collect more data"
    )

cluster_df = spark.createDataFrame(
    pdf[["user_key", "total_messages", "topics", "channels", "games", "community_summary", "cluster", "pca_x", "pca_y"]]
)
cluster_df.write.mode("overwrite").format("delta").saveAsTable(CLUSTERS_TABLE)

# COMMAND ----------

per_cluster = (
    spark.table(CLUSTERS_TABLE)
    .groupBy("cluster")
    .agg(
        F.count("*").alias("n_users"),
        F.avg("total_messages").alias("avg_messages"),
        F.slice(F.collect_list("community_summary"), 1, 20).alias("sample_summaries"),
        F.array_distinct(F.flatten(F.collect_list("topics"))).alias("topics"),
        F.array_distinct(F.flatten(F.collect_list("channels"))).alias("channels"),
        F.array_distinct(F.flatten(F.collect_list("games"))).alias("games"),
    )
)
per_cluster.createOrReplaceTempView("persona_clusters_tmp")

persona_schema = """
Return only valid JSON with this shape:
{
  "name": "memorable 2-4 word research label",
  "one_liner": "one sentence summary",
  "communication_style": "how this group communicates",
  "feature_preferences": ["three evidence-grounded preferences"],
  "support_needs": ["two or three likely support needs"],
  "research_questions": ["three questions a product team should validate"],
  "portrait_prompt": "optional fictional illustration prompt with no real person or brand"
}
Do not infer sensitive attributes, deposit behavior, wealth, age, gender, or individual intent.
""".replace("'", "''").replace("\n", "\\n")

spark.sql(f"""
CREATE OR REPLACE TABLE {PERSONAS_TABLE}_raw AS
SELECT
  cluster,
  n_users,
  avg_messages,
  ai_query(
    '{PERSONA_MODEL}',
    CONCAT(
      'Create an aggregate product-research persona from anonymous cluster summaries. ',
      'The result is a hypothesis for human validation, not a real person or measured segment.\\n\\n',
      'CLUSTER SIZE: ', CAST(n_users AS STRING), '\\n',
      'TOPICS: ', COALESCE(CONCAT_WS(', ', topics), 'none'), '\\n',
      'CHANNELS: ', COALESCE(CONCAT_WS(', ', channels), 'none'), '\\n',
      'GAMES: ', COALESCE(CONCAT_WS(', ', games), 'none'), '\\n',
      'SAMPLE SUMMARIES:\\n', CONCAT_WS('\\n---\\n', sample_summaries), '\\n\\n',
      '{persona_schema}'
    )
  ) AS persona_json
FROM persona_clusters_tmp
""")

persona_struct = StructType([
    StructField("name", StringType()),
    StructField("one_liner", StringType()),
    StructField("communication_style", StringType()),
    StructField("feature_preferences", ArrayType(StringType())),
    StructField("support_needs", ArrayType(StringType())),
    StructField("research_questions", ArrayType(StringType())),
    StructField("portrait_prompt", StringType()),
])

parsed = (
    spark.table(f"{PERSONAS_TABLE}_raw")
    .withColumn("persona_clean", F.regexp_replace(F.regexp_replace("persona_json", r"```json", ""), r"```", ""))
    .withColumn("persona", F.from_json("persona_clean", persona_struct))
    .select(
        "cluster", "n_users", "avg_messages",
        F.col("persona.name").alias("name"),
        F.col("persona.one_liner").alias("one_liner"),
        F.col("persona.communication_style").alias("communication_style"),
        F.col("persona.feature_preferences").alias("feature_preferences"),
        F.col("persona.support_needs").alias("support_needs"),
        F.col("persona.research_questions").alias("research_questions"),
        F.col("persona.portrait_prompt").alias("portrait_prompt"),
        "persona_json",
    )
)
parsed.write.mode("overwrite").format("delta").saveAsTable(PERSONAS_TABLE)
print(f"wrote personas to {PERSONAS_TABLE}")
