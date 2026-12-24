import sqlite3

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.store.sqlite import SqliteStore

from quizmate.utils.config import config as app_config


def config_for(learner_id: str, session_id: str) -> dict:
    thread_id = f"{learner_id}-{session_id}"
    return {'configurable': {'thread_id': thread_id}}

DB_PATH = app_config["storage"]["db_path"]

checkpoint_conn = sqlite3.connect(DB_PATH, check_same_thread=False)

store_conn = sqlite3.connect(DB_PATH, check_same_thread=False, isolation_level=None)

checkpointer = SqliteSaver(conn = checkpoint_conn)

store = SqliteStore(store_conn)

store.setup()
