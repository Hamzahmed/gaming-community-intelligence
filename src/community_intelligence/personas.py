from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

from .labels import normalize_label
from .models import ChatMessage, PersonaCard, UserProfile
from .privacy import pseudonymize_user, redact_text

TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z'-]{2,}")
EXTRA_STOP_WORDS = {
    "game", "games", "really", "today", "thing", "things", "just", "like",
    "yeah", "still", "also", "would", "could", "this", "that",
}


def build_user_profiles(
    messages: Iterable[ChatMessage],
    *,
    min_messages: int = 3,
    max_messages: int = 30,
    salt: str,
) -> list[UserProfile]:
    if min_messages < 1 or max_messages < 1:
        raise ValueError("message limits must be positive")
    grouped: dict[str, list[ChatMessage]] = defaultdict(list)
    for message in messages:
        if message.user_id:
            grouped[message.user_id].append(message)

    profiles: list[UserProfile] = []
    for user_id, rows in sorted(grouped.items()):
        rows = sorted(rows, key=lambda row: (row.timestamp, row.message_id), reverse=True)
        if len(rows) < min_messages:
            continue
        sampled = rows[:max_messages]
        sentiments = Counter(
            normalize_label(row.sentiment) for row in rows if row.sentiment is not None
        )
        profiles.append(
            UserProfile(
                user_key=pseudonymize_user(user_id, salt=salt),
                total_messages=len(rows),
                messages=tuple(redact_text(row.text) for row in sampled),
                topics=tuple(sorted({row.topic for row in rows if row.topic})),
                channels=tuple(sorted({row.channel for row in rows if row.channel})),
                games=tuple(sorted({row.game for row in rows if row.game})),
                positive=sentiments["Positive"],
                neutral=sentiments["Neutral"],
                negative=sentiments["Negative"],
            )
        )
    return profiles


def choose_cluster_count(n_profiles: int, requested: int) -> int:
    if n_profiles < 1:
        raise ValueError("at least one profile is required")
    if requested < 1:
        raise ValueError("requested cluster count must be positive")
    return min(n_profiles, requested)


def vectorize_profiles(profiles: Sequence[UserProfile]) -> np.ndarray:
    if not profiles:
        raise ValueError("at least one profile is required")
    vectorizer = TfidfVectorizer(max_features=256, ngram_range=(1, 2), min_df=1)
    try:
        matrix = vectorizer.fit_transform([profile.summary_text for profile in profiles])
        return matrix.toarray().astype(np.float32)
    except ValueError as exc:
        if "empty vocabulary" not in str(exc).lower():
            raise
        return np.asarray(
            [
                [
                    profile.positive,
                    profile.neutral,
                    profile.negative,
                    profile.total_messages,
                ]
                for profile in profiles
            ],
            dtype=np.float32,
        )


def normalize_embedding(value: Any) -> np.ndarray:
    if isinstance(value, str):
        value = json.loads(value)
    vector = np.asarray(value, dtype=np.float32)
    if vector.ndim != 1 or not vector.size:
        raise ValueError("embedding must be a non-empty one-dimensional vector")
    if not np.all(np.isfinite(vector)):
        raise ValueError("embedding contains a non-finite value")
    return vector


def cluster_embeddings(
    embeddings: Sequence[Sequence[float]] | np.ndarray,
    *,
    requested_clusters: int,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    matrix = np.asarray(embeddings, dtype=np.float32)
    if matrix.ndim != 2 or matrix.shape[0] < 1 or matrix.shape[1] < 1:
        raise ValueError("embeddings must be a non-empty two-dimensional matrix")
    if not np.all(np.isfinite(matrix)):
        raise ValueError("embeddings contain a non-finite value")

    n_clusters = choose_cluster_count(matrix.shape[0], requested_clusters)
    if n_clusters == 1:
        labels = np.zeros(matrix.shape[0], dtype=int)
    else:
        labels = KMeans(n_clusters=n_clusters, random_state=seed, n_init=10).fit_predict(matrix)

    if matrix.shape[0] == 1:
        coordinates = np.zeros((1, 2), dtype=float)
    else:
        dimensions = min(2, matrix.shape[0], matrix.shape[1])
        if dimensions == 1:
            first = PCA(n_components=1, random_state=seed).fit_transform(matrix)[:, 0]
            coordinates = np.column_stack([first, np.zeros_like(first)])
        else:
            coordinates = PCA(n_components=2, random_state=seed).fit_transform(matrix)
    return labels.astype(int), coordinates.astype(float)


def _top_values(values: Iterable[str], limit: int = 3) -> tuple[str, ...]:
    return tuple(value for value, _ in Counter(values).most_common(limit))


def _keywords(profiles: Sequence[UserProfile], limit: int = 6) -> tuple[str, ...]:
    stop_words = set(ENGLISH_STOP_WORDS) | EXTRA_STOP_WORDS
    counts: Counter[str] = Counter()
    for profile in profiles:
        for message in profile.messages:
            for token in TOKEN_RE.findall(message.lower()):
                if token not in stop_words:
                    counts[token] += 1
    return tuple(token for token, _ in counts.most_common(limit))


def build_persona_cards(
    profiles: Sequence[UserProfile],
    labels: Sequence[int],
    *,
    minimum_cluster_size: int = 1,
) -> list[PersonaCard]:
    if len(profiles) != len(labels):
        raise ValueError("profiles and labels must have the same length")
    if minimum_cluster_size < 1:
        raise ValueError("minimum_cluster_size must be at least 1")
    grouped: dict[int, list[UserProfile]] = defaultdict(list)
    for profile, label in zip(profiles, labels):
        grouped[int(label)].append(profile)

    cards: list[PersonaCard] = []
    for cluster_id, rows in sorted(grouped.items()):
        if len(rows) < minimum_cluster_size:
            continue
        sentiments = {
            "Positive": sum(row.positive for row in rows),
            "Neutral": sum(row.neutral for row in rows),
            "Negative": sum(row.negative for row in rows),
        }
        dominant = max(sentiments, key=lambda key: (sentiments[key], key))
        topics = _top_values(value for row in rows for value in row.topics)
        channels = _top_values(value for row in rows for value in row.channels)
        games = _top_values(value for row in rows for value in row.games)
        keywords = _keywords(rows)
        subject = (topics[0] if topics else "community").replace("-", " ").title()
        suffix = {
            "Positive": "Enthusiasts",
            "Neutral": "Observers",
            "Negative": "Problem Spotters",
        }[dominant]
        style = {
            "Positive": "energetic and recommendation-oriented",
            "Neutral": "practical and information-seeking",
            "Negative": "direct and quick to surface friction",
        }[dominant]
        cards.append(
            PersonaCard(
                cluster_id=cluster_id,
                name=f"{subject} {suffix}",
                one_liner=(
                    f"A group of {len(rows)} community members centered on "
                    f"{topics[0] if topics else 'general product discussion'}."
                ),
                n_users=len(rows),
                dominant_sentiment=dominant,
                top_topics=topics,
                top_channels=channels,
                top_games=games,
                top_keywords=keywords,
                communication_style=style,
                product_signal=(
                    "Review the underlying messages before acting; this card summarizes "
                    "a cluster and is not a prediction about an individual."
                ),
            )
        )
    return cards


def parse_persona_json(raw: str, *, required: Sequence[str]) -> dict[str, Any]:
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.IGNORECASE)
    value = json.loads(cleaned)
    if not isinstance(value, dict):
        raise ValueError("persona output must be a JSON object")
    missing = [field for field in required if not value.get(field)]
    if missing:
        raise ValueError(f"persona output is missing required fields: {', '.join(missing)}")
    return value


def build_research_prompt(card: PersonaCard, question: str) -> str:
    if not question.strip():
        raise ValueError("question must not be empty")
    return (
        "You are simulating a model-generated aggregate research persona, not a real user. "
        "Answer only from the supplied cluster summary. Do not infer sensitive attributes, "
        "present the response as measured user research, or recommend manipulative targeting.\n\n"
        f"PERSONA: {card.name}\n"
        f"SUMMARY: {card.one_liner}\n"
        f"COMMUNICATION STYLE: {card.communication_style}\n"
        f"TOP TOPICS: {', '.join(card.top_topics) or 'none'}\n"
        f"TOP KEYWORDS: {', '.join(card.top_keywords) or 'none'}\n\n"
        f"PRODUCT-RESEARCH QUESTION: {question}\n\n"
        "Return a brief hypothetical reaction followed by two assumptions that a human researcher "
        "should validate against source messages or direct research."
    )
