from __future__ import annotations

from collections import defaultdict
from typing import Iterable

from .labels import normalize_label
from .models import ChatMessage


def aggregate_sentiment(
    messages: Iterable[ChatMessage], *, by_topic: bool = True
) -> list[dict[str, object]]:
    grouped: dict[tuple[str, str | None], dict[str, int]] = defaultdict(
        lambda: {"Positive": 0, "Neutral": 0, "Negative": 0}
    )
    for message in messages:
        if message.sentiment is None:
            continue
        date = message.timestamp[:10]
        topic = message.topic if by_topic else None
        grouped[(date, topic)][normalize_label(message.sentiment)] += 1

    result: list[dict[str, object]] = []
    for (date, topic), counts in sorted(grouped.items()):
        total = sum(counts.values())
        negative = counts["Negative"]
        result.append(
            {
                "date": date,
                "topic": topic,
                **counts,
                "total": total,
                "positive_negative_ratio": (
                    round(counts["Positive"] / negative, 4) if negative else None
                ),
                "net_sentiment": (
                    round((counts["Positive"] - negative) / total, 4) if total else None
                ),
            }
        )
    return result
