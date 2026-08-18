import pytest

from community_intelligence.labels import balanced_sample, normalize_label
from community_intelligence.models import ChatMessage
from community_intelligence.scoring import score_messages


def test_normalize_label_accepts_ids_and_case() -> None:
    assert normalize_label(0) == "Neutral"
    assert normalize_label("positive") == "Positive"
    with pytest.raises(ValueError):
        normalize_label("mixed")


def test_balanced_sample_caps_each_class() -> None:
    rows = [
        ChatMessage(str(i), "text", "2026-01-01", sentiment=label)
        for label in ("Positive", "Neutral", "Negative")
        for i in range(5)
    ]
    sample = balanced_sample(rows, max_per_label=2)
    counts = {label: 0 for label in ("Positive", "Neutral", "Negative")}
    for row in sample:
        counts[row.sentiment] += 1
    assert counts == {"Positive": 2, "Neutral": 2, "Negative": 2}


def test_scoring_is_batched_and_preserves_metadata() -> None:
    calls = []

    def scorer(texts):
        calls.append(list(texts))
        return ["Positive" if "good" in text else "Neutral" for text in texts]

    rows = [
        ChatMessage(str(i), text, "2026-01-01", user_id="u1", channel="general")
        for i, text in enumerate(["good", "ok", "good"])
    ]
    scored = score_messages(rows, scorer, batch_size=2)
    assert [row.sentiment for row in scored] == ["Positive", "Neutral", "Positive"]
    assert all(row.user_id == "u1" for row in scored)
    assert calls == [["good", "ok"], ["good"]]
