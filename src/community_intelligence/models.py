from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class ChatMessage:
    message_id: str
    text: str
    timestamp: str
    topic: str | None = None
    sentiment: str | None = None
    user_id: str | None = None
    channel: str | None = None
    game: str | None = None
    role: str | None = None
    xp: float | None = None
    rank: float | None = None

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "ChatMessage":
        def optional_text(name: str) -> str | None:
            raw = value.get(name)
            return str(raw) if raw not in (None, "") else None

        def optional_float(name: str) -> float | None:
            raw = value.get(name)
            return float(raw) if raw not in (None, "") else None

        return cls(
            message_id=str(value["message_id"]),
            text=str(value["text"]),
            timestamp=str(value["timestamp"]),
            topic=optional_text("topic"),
            sentiment=optional_text("sentiment"),
            user_id=optional_text("user_id"),
            channel=optional_text("channel"),
            game=optional_text("game"),
            role=optional_text("role"),
            xp=optional_float("xp"),
            rank=optional_float("rank"),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class UserProfile:
    user_key: str
    total_messages: int
    messages: tuple[str, ...]
    topics: tuple[str, ...]
    channels: tuple[str, ...]
    games: tuple[str, ...]
    positive: int
    neutral: int
    negative: int

    @property
    def summary_text(self) -> str:
        parts = [" ".join(self.messages)]
        if self.topics:
            parts.append("topics " + " ".join(self.topics))
        if self.games:
            parts.append("games " + " ".join(self.games))
        return " ".join(parts)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PersonaCard:
    cluster_id: int
    name: str
    one_liner: str
    n_users: int
    dominant_sentiment: str
    top_topics: tuple[str, ...]
    top_channels: tuple[str, ...]
    top_games: tuple[str, ...]
    top_keywords: tuple[str, ...]
    communication_style: str
    product_signal: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
