# Source boundaries

## Recovered sentiment material

The earlier sentiment archive supports:

- MongoDB/Spark ingestion;
- labeled Positive, Neutral, and Negative messages;
- balanced samples;
- a 70/30 split;
- DistilBERT fine-tuning;
- accuracy and weighted-F1 hooks;
- MLflow tracking and registration;
- batch scoring and Delta outputs;
- daily sentiment aggregation.

## Recovered persona material

The recovered persona notebook supports:

- chat cleaning and wager-context flattening;
- user-level aggregation;
- LLM-generated vibe summaries;
- embedding generation;
- KMeans clustering and PCA projection;
- structured persona-card generation;
- optional portraits;
- an ask-a-persona demonstration.

## Public refactor decisions

- sentiment and personas are combined because the persona project is a direct extension of the same community-chat source;
- production names, tables, model endpoints, usernames, and wager/deposit targeting fields are removed;
- fixed cluster count is replaced with a safe bounded value;
- PCA fields are named correctly;
- final personas are aggregate research aids, not individual targeting profiles;
- the local demo uses synthetic data and deterministic substitutes.

## Not recovered

- original labeled and unlabeled message datasets;
- trained model artifacts and model registry history;
- LLM/embedding outputs;
- persona-card outputs or stakeholder deck;
- portrait images;
- production job configuration;
- model or clustering evaluations;
- product decisions influenced by the analysis.

A separate recovered notebook is an exploratory PySpark/video-game-sales exercise with a small pretrained sentiment example. It is not used here because it is weaker than, and separate from, the production-shaped sentiment/persona workflow.
