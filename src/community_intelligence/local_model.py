from __future__ import annotations

from collections.abc import Sequence


class KeywordSentimentScorer:
    """Deterministic demo scorer; the Databricks notebook uses DistilBERT."""

    positive = {
        "love", "great", "fun", "smooth", "better", "awesome", "favorite",
        "clean", "helpful", "fixed", "nice", "good",
    }
    negative = {
        "hate", "broken", "lag", "worse", "bad", "crash", "crashed",
        "confusing", "slow", "stuck", "annoying", "bug",
    }

    def __call__(self, texts: Sequence[str]) -> list[str]:
        labels = []
        for text in texts:
            words = {word.strip(".,!?;:()[]").lower() for word in text.split()}
            positive = len(words & self.positive)
            negative = len(words & self.negative)
            if positive > negative:
                labels.append("Positive")
            elif negative > positive:
                labels.append("Negative")
            else:
                labels.append("Neutral")
        return labels
