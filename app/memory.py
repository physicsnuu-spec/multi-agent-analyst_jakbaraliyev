"""
F10 — Long-term memory.

A separate vector-store collection that stores every (question, answer)
turn. Before the supervisor plans, we pull the top-k most relevant past
turns and add them to the state so follow-up questions like
"and the previous year?" can be answered correctly.
"""
from qdrant_client.http.models import Distance, VectorParams
from langchain_qdrant import QdrantVectorStore
from langchain_core.documents import Document

from app.config import embeddings
from app.vectorstore import get_qdrant_client, get_embedding_dim

MEMORY_COLLECTION = "conversation_memory"

_memory_store = None


def _get_memory_store() -> QdrantVectorStore:
    global _memory_store
    if _memory_store is None:
        client = get_qdrant_client()
        existing = [c.name for c in client.get_collections().collections]
        if MEMORY_COLLECTION not in existing:
            client.create_collection(
                collection_name=MEMORY_COLLECTION,
                vectors_config=VectorParams(size=get_embedding_dim(), distance=Distance.COSINE),
            )
        _memory_store = QdrantVectorStore(
            client=client, collection_name=MEMORY_COLLECTION, embedding=embeddings
        )
    return _memory_store


def recall(question: str, k: int = 3) -> list[str]:
    """Returns the top-k most relevant past (question, answer) turns."""
    store = _get_memory_store()
    try:
        docs = store.similarity_search(question, k=k)
        return [d.page_content for d in docs]
    except Exception:
        return []  # empty memory on first-ever run is expected, not an error


def remember(question: str, answer: str) -> None:
    """Stores this turn so future questions can recall it."""
    store = _get_memory_store()
    text = f"Q: {question}\nA: {answer}"
    store.add_documents([Document(page_content=text)])
