"""Offline tests for the course notes and the note tools. No embedding calls."""

from quizmate.agents.tools import TOPICS, get_note
from quizmate.ingestion.loader import load_notes, parse_front_matter


def test_parse_front_matter():
    assert parse_front_matter("---\ntopic: x\nlevel: a\n---\nbody") == (
        {"topic": "x", "level": "a"},
        "body",
    )
    assert parse_front_matter("plain") == ({}, "plain")


def test_there_is_one_note_per_topic():
    notes = load_notes()
    assert len(notes) == 12
    assert sorted(doc.metadata["topic"] for doc in notes) == sorted(TOPICS)


def test_note_text_starts_with_a_header_line():
    lists = next(doc for doc in load_notes() if doc.metadata["topic"] == "lists")
    meta = lists.metadata
    assert (
        lists.page_content.splitlines()[0] == f"{meta['title']} ({meta['topic']}, {meta['level']})"
    )


def test_get_note_rejects_an_unknown_topic():
    assert get_note.invoke({"topic": "Pandas "}) == (
        "'pandas' is not one of the course topics.\nTopics: " + ", ".join(TOPICS)
    )
