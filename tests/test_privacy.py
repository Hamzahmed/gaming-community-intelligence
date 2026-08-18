import pytest

from community_intelligence.privacy import pseudonymize_user, redact_text


def test_redaction_removes_common_identifiers() -> None:
    value = redact_text(
        "email person@example.com, visit https://example.com, or call 212-555-1212"
    )
    assert "person@example.com" not in value
    assert "https://example.com" not in value
    assert "212-555-1212" not in value


def test_pseudonyms_are_deterministic_and_salt_scoped() -> None:
    assert pseudonymize_user("abc", salt="one") == pseudonymize_user("abc", salt="one")
    assert pseudonymize_user("abc", salt="one") != pseudonymize_user("abc", salt="two")
    with pytest.raises(ValueError):
        pseudonymize_user("abc", salt="")
