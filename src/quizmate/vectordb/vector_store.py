from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv
from quizmate.ingestion.loader import load_notes

load_dotenv()

def build_store():
    notes = load_notes()
    ids = [doc.metadata['topic'] for doc in notes]
    store = Chroma(
        collection_name="notes",
        embedding_function= OpenAIEmbeddings(model = "text-embedding-3-small"),
        persist_directory="kb_db"
    )
    store.add_documents(notes, ids = ids)
    return store

def load_store():
    store = Chroma(
            collection_name="notes",
            embedding_function= OpenAIEmbeddings(model = "text-embedding-3-small"),
            persist_directory="kb_db"
    )
    return store
