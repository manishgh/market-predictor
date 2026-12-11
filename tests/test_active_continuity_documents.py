from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
ACTIVE_HANDOFF = REPOSITORY_ROOT / "docs" / "reviews" / "active_edge_rebuild_handoff.md"


def test_active_continuity_documents_have_one_current_step() -> None:
    handoff = ACTIVE_HANDOFF.read_text(encoding="utf-8")
    assert handoff.count("Exact next checkpoint:") == 1


def test_active_continuity_documents_have_no_control_characters() -> None:
    text = ACTIVE_HANDOFF.read_text(encoding="utf-8")
    invalid = sorted({ord(character) for character in text if ord(character) < 32 and character not in "\n\r\t"})
    assert invalid == [], f"{ACTIVE_HANDOFF} contains control characters: {invalid}"
