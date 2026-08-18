from __future__ import annotations

import csv
from importlib.resources import files
import json
from pathlib import Path

from .aggregation import aggregate_sentiment
from .local_model import KeywordSentimentScorer
from .models import ChatMessage
from .personas import (
    build_persona_cards,
    build_user_profiles,
    cluster_embeddings,
    vectorize_profiles,
)
from .scoring import score_messages


def main() -> None:
    sample = files("community_intelligence").joinpath("sample_data/chat_messages.csv")
    with sample.open(newline="", encoding="utf-8") as handle:
        rows = [ChatMessage.from_dict(row) for row in csv.DictReader(handle)]

    scored = score_messages(rows, KeywordSentimentScorer(), batch_size=8)
    trends = aggregate_sentiment(scored)
    profiles = build_user_profiles(scored, min_messages=3, max_messages=8, salt="public-demo")
    embeddings = vectorize_profiles(profiles)
    labels, coordinates = cluster_embeddings(
        embeddings, requested_clusters=min(3, len(profiles)), seed=42
    )
    cards = build_persona_cards(profiles, labels, minimum_cluster_size=2)

    output = Path.cwd() / "local-output"
    output.mkdir(exist_ok=True)
    payloads = {
        "scored_messages.json": [row.to_dict() for row in scored],
        "sentiment_trends.json": trends,
        "user_profiles.json": [
            {
                **profile.to_dict(),
                "pca_x": float(coordinates[i, 0]),
                "pca_y": float(coordinates[i, 1]),
                "cluster": int(labels[i]),
            }
            for i, profile in enumerate(profiles)
        ],
        "persona_cards.json": [card.to_dict() for card in cards],
    }
    for name, payload in payloads.items():
        (output / name).write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(
        json.dumps(
            {
                "sentiment_rows": len(trends),
                "profiles": len(profiles),
                "personas": len(cards),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
