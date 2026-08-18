from community_intelligence.aggregation import aggregate_sentiment
from community_intelligence.models import ChatMessage


def test_daily_topic_aggregation_and_ratios() -> None:
    rows = [
        ChatMessage("1", "x", "2026-01-01T00:00:00Z", "launch", "Positive"),
        ChatMessage("2", "x", "2026-01-01T00:01:00Z", "launch", "Positive"),
        ChatMessage("3", "x", "2026-01-01T00:02:00Z", "launch", "Negative"),
        ChatMessage("4", "x", "2026-01-01T00:03:00Z", "launch", "Neutral"),
    ]
    assert aggregate_sentiment(rows)[0]["net_sentiment"] == 0.25
    assert aggregate_sentiment(rows)[0]["positive_negative_ratio"] == 2.0


def test_ratio_is_null_when_no_negative_messages() -> None:
    result = aggregate_sentiment([ChatMessage("1", "x", "2026-01-01", None, "Positive")])
    assert result[0]["positive_negative_ratio"] is None
