"""Offline tests for saved facts and quiz scores, on an in-memory store. No model calls."""

from langgraph.store.memory import InMemoryStore

from quizmate.memory.memory import (
    MemoryDecision,
    MemoryItem,
    facts_namespace,
    forget_learner,
    format_memory,
    read_facts,
    read_scores,
    save_new_facts,
    scores_namespace,
    update_score,
)

RESULT = {"topic": "lists", "score": 1, "total": 2, "missed": [{"question": "q?"}]}


def test_namespaces():
    assert facts_namespace("riya") == ("learner", "riya", "facts")
    assert scores_namespace("riya") == ("learner", "riya", "scores")


def test_only_new_facts_are_saved():
    store = InMemoryStore()
    decision = MemoryDecision(
        should_write=True,
        memories=[
            MemoryItem(text="Riya likes tables.", is_new=True),
            MemoryItem(text="Old.", is_new=False),
        ],
    )
    assert save_new_facts(store, "riya", decision) == ["Riya likes tables."]
    assert save_new_facts(store, "riya", MemoryDecision(should_write=False)) == []
    assert read_facts(store, "riya") == ["Riya likes tables."]


def test_update_score_keeps_attempts_and_best():
    store = InMemoryStore()
    assert update_score(store, "riya", RESULT) == {
        "topic": "lists",
        "attempts": 1,
        "last_score": 1,
        "last_total": 2,
        "best": 1,
        "last_missed": ["q?"],
    }
    assert update_score(store, "riya", {**RESULT, "score": 2, "missed": []}) == {
        "topic": "lists",
        "attempts": 2,
        "last_score": 2,
        "last_total": 2,
        "best": 2,
        "last_missed": [],
    }
    assert list(read_scores(store, "riya")) == ["lists"]


def test_format_memory():
    store = InMemoryStore()
    save_new_facts(
        store,
        "riya",
        MemoryDecision(
            should_write=True, memories=[MemoryItem(text="Riya likes tables.", is_new=True)]
        ),
    )
    update_score(store, "riya", {**RESULT, "score": 2, "missed": []})
    assert format_memory("Riya", read_facts(store, "riya"), read_scores(store, "riya")) == (
        "What you know about Riya:\n- Riya likes tables.\n\nQuiz history:\n- lists: 2 of 2 last time (best 2, 1 attempts)."
    )
    assert format_memory("Riya", [], {}) == ""


def test_forget_learner_deletes_facts_and_scores():
    store = InMemoryStore()
    save_new_facts(
        store,
        "riya",
        MemoryDecision(
            should_write=True, memories=[MemoryItem(text="Riya likes tables.", is_new=True)]
        ),
    )
    update_score(store, "riya", RESULT)
    assert forget_learner(store, "riya") == {"facts": 1, "scores": 1}
    assert read_facts(store, "riya") == []
    assert read_scores(store, "riya") == {}
