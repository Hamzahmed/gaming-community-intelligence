# Gaming Community Intelligence: Sentiment & Personas

A Databricks and PySpark workflow that turns community chat into two useful product signals:

1. **sentiment trends** around launches, features, and recurring issues; and
2. **aggregate research personas** that summarize how different parts of the community communicate and what they care about.

This public repository combines an original sentiment-analysis workflow with its later persona extension. It uses synthetic messages and deliberately avoids retaining usernames or generating individual targeting recommendations.

## Business question

Community chat contains fast, honest product feedback, but reading it message by message does not scale. This project creates a repeatable path from raw conversation to trendable metrics and research-ready archetypes:

```mermaid
flowchart LR
    A[(MongoDB / Delta chat)] --> B[Clean and redact]
    B --> C[DistilBERT sentiment model]
    C --> D[(Message-level predictions)]
    D --> E[(Daily and topic trends)]

    B --> F[Pseudonymous user aggregation]
    F --> G[LLM conversation summaries]
    G --> H[Embeddings]
    H --> I[KMeans clusters]
    I --> J[Aggregate persona cards]
    J --> K[Research Q&A simulation]
```

## What it demonstrates

### Sentiment analytics

- MongoDB-to-Spark ingestion and Delta outputs;
- balanced Positive, Neutral, and Negative training data;
- three-class DistilBERT fine-tuning;
- weighted F1 and accuracy evaluation hooks;
- MLflow experiment logging and model registration;
- GPU-aware batch inference;
- daily and topic-level sentiment trends;
- safe positive-to-negative and net-sentiment metrics.

### Persona research

- light PII redaction before model use;
- secret-scoped pseudonymous user identifiers;
- deterministic recent-message sampling;
- user-level LLM summaries and embedding generation;
- KMeans clustering with cluster-count safeguards and minimum-size suppression;
- PCA coordinates for a two-dimensional community map;
- structured persona cards for product research;
- a clearly labeled persona-simulation prompt for stakeholder questions.

## Run the local demo

The local demo does not download a transformer or call an LLM. It uses a deterministic sentiment scorer, TF-IDF vectors, KMeans, and synthetic chat so the pipeline mechanics are immediately inspectable.

```bash
python -m pip install -e '.[dev]'
community-intelligence-demo
pytest
```

Outputs are written to `local-output/`:

```text
scored_messages.json
sentiment_trends.json
user_profiles.json
persona_cards.json
```

## Databricks workflow

1. [`01_ingest_mongodb_to_delta.py`](notebooks/01_ingest_mongodb_to_delta.py)
2. [`02_train_distilbert.py`](notebooks/02_train_distilbert.py)
3. [`03_score_chat_messages.py`](notebooks/03_score_chat_messages.py)
4. [`04_aggregate_sentiment.py`](notebooks/04_aggregate_sentiment.py)
5. [`05_build_personas.py`](notebooks/05_build_personas.py)
6. [`06_research_persona_qa.py`](notebooks/06_research_persona_qa.py)

The model- and Databricks-dependent paths are source-derived references and are not exercised by the lightweight CI suite.

## Repository layout

```text
src/community_intelligence/   reusable sentiment, privacy, clustering, and persona logic
notebooks/                     Databricks ingestion, training, scoring, and persona workflows
sample_data/                   synthetic community messages
scripts/                       local demonstration entrypoint
tests/                         deterministic unit tests
docs/                          architecture, privacy, and source boundaries
```

## Privacy and interpretation

The personas are **aggregate, model-generated research artifacts**, not real people and not ground truth about any individual. The public version removes the original deposit, VIP, age-energy, and cross-sell fields and focuses instead on communication patterns, feature preferences, support needs, and product questions. See [`docs/PRIVACY_AND_LIMITS.md`](docs/PRIVACY_AND_LIMITS.md).

## Source boundary

The recovered files support the sentiment and persona architectures represented here, but they do not include the original data, model artifacts, MLflow runs, stakeholder deck, production schedule, evaluation results, or downstream dashboard. No accuracy, volume, runtime, or business-impact claims are invented. See [`docs/SOURCE_BOUNDARIES.md`](docs/SOURCE_BOUNDARIES.md).
