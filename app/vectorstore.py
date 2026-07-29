"""
F2 — Ingestion & vector store.

Loads documents -> chunks -> embeds -> stores in Qdrant.
Uses EMBEDDED Qdrant (a local on-disk instance, path=QDRANT_PATH) by
default, so no signup or server is required. If QDRANT_URL is set in
.env, it connects to Qdrant Cloud instead.
"""
import glob
import os

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, VectorParams

from app.config import embeddings, QDRANT_URL, QDRANT_API_KEY, QDRANT_PATH, QDRANT_COLLECTION

_embedding_dim_cache = None


def get_embedding_dim() -> int:
    """Detects the embedding vector size with one real call, then caches it.
    We can't hardcode this because the proxy's embedding model may not be
    the same dimensionality as Google's direct text-embedding-004 (768)."""
    global _embedding_dim_cache
    if _embedding_dim_cache is None:
        _embedding_dim_cache = len(embeddings.embed_query("dimension probe"))
    return _embedding_dim_cache


_qdrant_client_cache = None


def get_qdrant_client() -> QdrantClient:
    """Returns a single shared QdrantClient instance. Embedded (local-file)
    Qdrant only allows ONE process/client to hold the storage folder lock at
    a time -- so both the document vectorstore and the memory module (F10)
    MUST reuse this same cached client instead of each opening their own."""
    global _qdrant_client_cache
    if _qdrant_client_cache is None:
        if QDRANT_URL:
            _qdrant_client_cache = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY or None)
        else:
            os.makedirs(QDRANT_PATH, exist_ok=True)
            _qdrant_client_cache = QdrantClient(path=QDRANT_PATH)
    return _qdrant_client_cache


def ensure_collection(client: QdrantClient):
    existing = [c.name for c in client.get_collections().collections]
    if QDRANT_COLLECTION not in existing:
        client.create_collection(
            collection_name=QDRANT_COLLECTION,
            vectors_config=VectorParams(size=get_embedding_dim(), distance=Distance.COSINE),
        )


def get_vectorstore() -> QdrantVectorStore:
    client = get_qdrant_client()
    ensure_collection(client)
    return QdrantVectorStore(
        client=client,
        collection_name=QDRANT_COLLECTION,
        embedding=embeddings,
    )


def ingest_documents(doc_dir: str = "data/documents") -> int:
    """Loads every .md/.txt file in doc_dir, chunks it, and adds it to Qdrant.
    Returns the number of chunks stored."""
    paths = glob.glob(os.path.join(doc_dir, "*.md")) + glob.glob(os.path.join(doc_dir, "*.txt"))
    if not paths:
        raise FileNotFoundError(f"No .md/.txt documents found in {doc_dir}")

    docs = []
    for p in paths:
        docs.extend(TextLoader(p, encoding="utf-8").load())

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    chunks = splitter.split_documents(docs)

    vectorstore = get_vectorstore()
    vectorstore.add_documents(chunks)
    return len(chunks)


if __name__ == "__main__":
    n = ingest_documents()
    print(f"Ingested {n} chunks into Qdrant collection '{QDRANT_COLLECTION}'.")
