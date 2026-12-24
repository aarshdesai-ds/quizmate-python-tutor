from dotenv import load_dotenv

from quizmate.vectordb.vector_store import build_store

load_dotenv()

if __name__ == "__main__":
    store = build_store()
    print(f"Built the notes store: {len(store.get()['ids'])} notes in kb_db.")
