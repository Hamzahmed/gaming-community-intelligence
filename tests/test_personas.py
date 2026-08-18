import json
import numpy as np
import pytest

from community_intelligence.models import ChatMessage
from community_intelligence.personas import (
    build_persona_cards,
    build_research_prompt,
    build_user_profiles,
    choose_cluster_count,
    cluster_embeddings,
    parse_persona_json,
    vectorize_profiles,
)


def messages():
    return [
        ChatMessage("1", "love the new map", "2026-01-03", "map", "Positive", "u1", "general", "Arena"),
        ChatMessage("2", "map routes are great", "2026-01-02", "map", "Positive", "u1", "general", "Arena"),
        ChatMessage("3", "night mode please", "2026-01-01", "map", "Neutral", "u1", "feedback", "Arena"),
        ChatMessage("4", "mobile app crashed", "2026-01-03", "mobile", "Negative", "u2", "support", "Puzzle"),
        ChatMessage("5", "loading is slow", "2026-01-02", "mobile", "Negative", "u2", "support", "Puzzle"),
        ChatMessage("6", "status page please", "2026-01-01", "mobile", "Neutral", "u2", "feedback", "Puzzle"),
    ]


def test_profiles_are_pseudonymous_and_recent_first() -> None:
    profiles = build_user_profiles(messages(), min_messages=3, max_messages=2, salt="test")
    assert len(profiles) == 2
    assert all(profile.user_key not in {"u1", "u2"} for profile in profiles)
    assert profiles[0].total_messages == 3
    assert len(profiles[0].messages) == 2


def test_dynamic_cluster_count_and_coordinates() -> None:
    profiles = build_user_profiles(messages(), min_messages=3, salt="test")
    matrix = vectorize_profiles(profiles)
    labels, coordinates = cluster_embeddings(matrix, requested_clusters=10)
    assert choose_cluster_count(2, 10) == 2
    assert labels.shape == (2,)
    assert coordinates.shape == (2, 2)
    assert np.all(np.isfinite(coordinates))


def test_cards_and_research_prompt_are_aggregate() -> None:
    profiles = build_user_profiles(messages(), min_messages=3, salt="test")
    cards = build_persona_cards(profiles, [0, 1])
    assert len(cards) == 2
    prompt = build_research_prompt(cards[0], "How might this group react to a tutorial change?")
    assert "not a real user" in prompt
    assert "sensitive attributes" in prompt


def test_persona_json_parser() -> None:
    raw = '''```json\n{"name":"Helpers","one_liner":"They answer questions"}\n```'''
    value = parse_persona_json(raw, required=["name", "one_liner"])
    assert value["name"] == "Helpers"
    with pytest.raises(ValueError):
        parse_persona_json(json.dumps({"name": "x"}), required=["name", "one_liner"])


def test_small_clusters_can_be_suppressed() -> None:
    profiles = build_user_profiles(messages(), min_messages=3, salt="test")
    cards = build_persona_cards(
        profiles, [0, 1], minimum_cluster_size=2
    )
    assert cards == []
