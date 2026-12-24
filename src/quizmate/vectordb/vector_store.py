from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings

from quizmate.ingestion.loader import load_notes
from quizmate.utils.config import config as app_config

load_dotenv()

def build_store():
    notes = load_notes()
    ids = [doc.metadata['topic'] for doc in notes]
    store = Chroma(
        collection_name=app_config["vectordb"]["collection_name"],
        embedding_function= OpenAIEmbeddings(model = app_config["embeddings"]["model"]),
        persist_directory=app_config["vectordb"]["persist_directory"]
    )
    store.add_documents(notes, ids = ids)
    return store

def load_store():
    store = Chroma(
            collection_name=app_config["vectordb"]["collection_name"],
            embedding_function= OpenAIEmbeddings(model = app_config["embeddings"]["model"]),
            persist_directory=app_config["vectordb"]["persist_directory"]
    )
    return store
