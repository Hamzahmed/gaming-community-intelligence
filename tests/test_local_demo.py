from importlib.resources import files
from pathlib import Path


def test_packaged_sample_matches_root_copy() -> None:
    packaged = files("community_intelligence").joinpath("sample_data/chat_messages.csv")
    root = Path(__file__).resolve().parents[1] / "sample_data" / "chat_messages.csv"
    assert packaged.read_text() == root.read_text()
