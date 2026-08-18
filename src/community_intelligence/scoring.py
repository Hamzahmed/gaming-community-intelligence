from __future__ import annotations

from typing import Callable, Iterable, Sequence

from .labels import normalize_label
from .models import ChatMessage

Scorer = Callable[[Sequence[str]], Sequence[str | int]]


def score_messages(
    messages: Iterable[ChatMessage], scorer: Scorer, *, batch_size: int = 32
) -> list[ChatMessage]:
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    rows = list(messages)
    scored: list[ChatMessage] = []
    for start in range(0, len(rows), batch_size):
        batch = rows[start : start + batch_size]
        labels = list(scorer([row.text for row in batch]))
        if len(labels) != len(batch):
            raise ValueError("scorer returned a different number of labels than messages")
        for row, label in zip(batch, labels):
            value = row.to_dict()
            value["sentiment"] = normalize_label(label)
            scored.append(ChatMessage.from_dict(value))
    return scored
