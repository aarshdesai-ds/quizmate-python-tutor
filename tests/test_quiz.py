"""Offline tests for the quiz logic: answers, shuffling, marking and scoring. No model calls."""

import random

import pytest

from quizmate.graph.quiz_graph import (
    LETTERS,
    clean_answer,
    finish,
    mark,
    route_after_mark,
    shuffle_question,
)

QUESTION = {"question": "q?", "options": ["w", "x", "y", "z"], "answer": "C", "explanation": "e"}


@pytest.mark.parametrize(
    ("given", "cleaned"),
    [("a", "A"), (" b) ", "B"), ("C.", "C"), ("d", "D"), ("e", ""), ("", ""), ("AB", "")],
)
def test_clean_answer(given, cleaned):
    assert clean_answer(given) == cleaned


def test_shuffle_keeps_the_correct_answer_and_does_not_change_the_original():
    shuffled = shuffle_question(QUESTION, random.Random(0))
    assert sorted(shuffled["options"]) == QUESTION["options"]
    assert shuffled["options"][LETTERS.index(shuffled["answer"])] == "y"
    assert QUESTION == {
        "question": "q?",
        "options": ["w", "x", "y", "z"],
        "answer": "C",
        "explanation": "e",
    }


def test_shuffle_with_a_fixed_seed():
    assert shuffle_question(QUESTION, random.Random(0)) == {
        "question": "q?",
        "options": ["y", "w", "x", "z"],
        "answer": "A",
        "explanation": "e",
    }


STATE = {"quiz_topic": "lists", "questions": [QUESTION, QUESTION], "current": 0}


def test_mark_right_answer():
    assert mark({**STATE, "last_answer": "C"}) == {
        "answers": [
            {
                "question": "q?",
                "given": "C",
                "correct": "C",
                "correct_text": "y",
                "right": True,
                "explanation": "e",
            }
        ],
        "current": 1,
    }


def test_mark_unreadable_answer_is_wrong():
    record = mark({**STATE, "last_answer": ""})["answers"][0]
    assert record["right"] is False
    assert record["given"] == ""


def test_route_after_mark():
    assert route_after_mark({"current": 1, "questions": [QUESTION, QUESTION]}) == "ask"
    assert route_after_mark({"current": 2, "questions": [QUESTION, QUESTION]}) == "finish"


def test_finish_counts_the_score_and_lists_missed_questions():
    right = mark({**STATE, "last_answer": "C"})["answers"][0]
    wrong = mark({**STATE, "last_answer": "A"})["answers"][0]
    result = finish({"quiz_topic": "lists", "answers": [right, wrong]})["quiz_result"]
    assert result == {"topic": "lists", "score": 1, "total": 2, "missed": [wrong]}
