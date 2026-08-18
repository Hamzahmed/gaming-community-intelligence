from __future__ import annotations

import random
from collections import defaultdict
from typing import Iterable

from .models import ChatMessage

LABEL_TO_ID = {"Neutral": 0, "Positive": 1, "Negative": 2}
ID_TO_LABEL = {value: key for key, value in LABEL_TO_ID.items()}


def normalize_label(value: str | int) -> str:
    if isinstance(value, int):
        try:
            return ID_TO_LABEL[value]
        except KeyError as exc:
            raise ValueError(f"unsupported sentiment ID: {value}") from exc
    label = value.strip().title()
    if label not in LABEL_TO_ID:
        raise ValueError(f"unsupported sentiment label: {value}")
    return label


def balanced_sample(
    messages: Iterable[ChatMessage], *, max_per_label: int, seed: int = 42
) -> list[ChatMessage]:
    if max_per_label < 1:
        raise ValueError("max_per_label must be at least 1")
    grouped: dict[str, list[ChatMessage]] = defaultdict(list)
    for message in messages:
        if message.sentiment is None:
            continue
        grouped[normalize_label(message.sentiment)].append(message)

    rng = random.Random(seed)
    result: list[ChatMessage] = []
    for label in LABEL_TO_ID:
        rows = list(grouped.get(label, []))
        rng.shuffle(rows)
        result.extend(rows[:max_per_label])
    rng.shuffle(result)
    return result
