# Architecture

## Sentiment path

```text
MongoDB chat
  -> Delta source table
  -> labeled training sample
  -> DistilBERT fine-tuning
  -> MLflow model registration
  -> bounded historical scoring
  -> message-level Delta table
  -> date/topic aggregates
```

## Persona path

```text
cleaned chat
  -> redact obvious PII
  -> secret-scoped pseudonymous user key
  -> deterministic recent-message bundle
  -> LLM community-style summary
  -> embedding
  -> KMeans cluster
  -> aggregate persona card
  -> clearly labeled research simulation
```

## Design decisions

- **Sentiment and personas share the same cleaned source.** One pipeline measures reaction over time; the other summarizes recurring communication and product-research patterns.
- **Personas are aggregate artifacts.** The public implementation does not preserve usernames or expose individual message bundles downstream.
- **Cluster count is bounded by the number of usable profiles.** A fixed ten-cluster setting fails on small runs; the reusable code caps it safely.
- **Coordinates are labeled PCA, not UMAP.** The recovered notebook used PCA but named the fields `umap_x` and `umap_y`; this repository fixes the contract.
- **The local demo is deterministic.** It demonstrates the data flow without pretending a keyword scorer or TF-IDF clustering is the production model.
