from __future__ import annotations

import hashlib
import hmac
import re

EMAIL_RE = re.compile(r"[\w.+'-]+@[\w.-]+\.[A-Za-z]{2,}")
URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
PHONE_RE = re.compile(r"(?<!\w)(?:\+?\d[\d\s().-]{8,}\d)(?!\w)")
LONG_NUMBER_RE = re.compile(r"\b\d{10,}\b")


def redact_text(text: str) -> str:
    value = EMAIL_RE.sub("[EMAIL]", text)
    value = URL_RE.sub("[URL]", value)
    value = PHONE_RE.sub("[PHONE]", value)
    return LONG_NUMBER_RE.sub("[NUMBER]", value)


def pseudonymize_user(user_id: str, *, salt: str) -> str:
    if not salt:
        raise ValueError("salt must not be empty")
    digest = hmac.new(salt.encode("utf-8"), user_id.encode("utf-8"), hashlib.sha256)
    return digest.hexdigest()[:16]
