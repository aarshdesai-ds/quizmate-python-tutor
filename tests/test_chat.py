"""Offline tests for the chat graph's routers and message helpers. No model calls."""

import sqlite3

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.store.memory import InMemoryStore

from quizmate.graph.chat_graph import (
    build_system_message,
    graph,
    learners,
    messages_to_remove,
    report_quiz,
    route_after_chat,
    route_after_start,
)
from quizmate.graph.storage import config_for

RESULT = {
    "topic": "lists",
    "score": 1,
    "total": 2,
    "missed": [{"question": "q?", "correct_text": "y", "explanation": "e"}],
}


def test_learners():
    assert list(learners) == ["riya", "omar", "sam"]


def test_route_after_start():
    assert route_after_start({"forget": True, "quiz_topic": "x"}) == "forget"
    assert route_after_start({"quiz_topic": "lists"}) == "quiz"
    assert route_after_start({}) == "remember"


def test_route_after_chat():
    tool_call = AIMessage(
        content="", tool_calls=[{"name": "get_note", "args": {"topic": "lists"}, "id": "1"}]
    )
    replies = [AIMessage(content=str(i), id=str(i)) for i in range(9)]
    assert route_after_chat({"messages": [tool_call]}) == "tools"
    assert route_after_chat({"messages": replies}) == "summarise"  # more than 8 messages
    assert route_after_chat({"messages": replies[:8]}) == "__end__"


def test_messages_to_remove_keeps_the_last_question_and_its_reply():
    messages = [
        HumanMessage(content="a", id="h1"),
        AIMessage(content="b", id="a1"),
        HumanMessage(content="c", id="h2"),
        AIMessage(content="d", id="a2"),
    ]
    assert [m.id for m in messages_to_remove(messages)] == ["h1", "a1"]


def test_system_message_includes_the_learner_memory_and_summary():
    content = build_system_message(
        "riya", "talked about lists", "What you know about Riya:\n- x"
    ).content
    assert "You are helping Riya, a beginner." in content
    assert content.endswith(
        "What you know about Riya:\n- x\nEarlier in this session:\ntalked about lists"
    )


def test_report_quiz_with_missed_questions_and_a_next_topic():
    state = {
        "learner_id": "omar",
        "quiz_result": RESULT,
        "next_topic": "loops",
        "next_reason": "Because.",
    }
    result = report_quiz(state)
    assert result["messages"][0].content == (
        "Omar, you scored 1 of 2 on lists.\n\nYou missed: q?\nThe answer was y: e\n\nStudy next: loops. Because."
    )
    assert result["quiz_topic"] == ""


def test_report_quiz_all_right():
    result = report_quiz({"learner_id": "sam", "quiz_result": {**RESULT, "score": 2, "missed": []}})
    assert result["messages"][0].content == "Sam, you scored 2 of 2 on lists.\n\nWell done!"


def test_config_for():
    assert config_for("riya", "abc123") == {"configurable": {"thread_id": "riya-abc123"}}


def test_a_saved_session_loads_back(tmp_path):
    # Uses a temporary database, so running the tests never touches your quizmate.db.
    conn = sqlite3.connect(tmp_path / "test.db", check_same_thread=False)
    config = config_for("riya", "test01")
    messages = [
        HumanMessage(content="what is a list?"),
        AIMessage(content="An ordered collection."),
    ]
    saved = graph.compile(checkpointer=SqliteSaver(conn), store=InMemoryStore())
    saved.update_state(config, {"messages": messages, "learner_id": "riya", "quiz_result": RESULT})
    reopened = graph.compile(checkpointer=SqliteSaver(conn), store=InMemoryStore())
    values = reopened.get_state(config).values
    conn.close()
    assert [(type(m), m.content) for m in values["messages"]] == [
        (HumanMessage, "what is a list?"),
        (AIMessage, "An ordered collection."),
    ]
    assert values["quiz_result"] == RESULT
