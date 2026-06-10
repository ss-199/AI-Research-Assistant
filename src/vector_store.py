from __future__ import annotations

import uuid
import chromadb
from langchain_core.documents import Document
from src.config import CHROMA_DIR, TOP_K, SIMILARITY_THRESHOLD
from src.embeddings import embed_text, embed_texts

_client: chromadb.ClientAPI | None = None
_collection: chromadb.Collection | None = None
_current_collection_name: str | None = None


def _get_client() -> chromadb.ClientAPI:
    global _client
    if _client is None:
        CHROMA_DIR.mkdir(parents=True, exist_ok=True)
        _client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    return _client


def _get_collection(name: str = "documents") -> chromadb.Collection:
    global _collection, _current_collection_name
    if _collection is None or _current_collection_name != name:
        _collection = _get_client().get_or_create_collection(
            name=name,
            metadata={"hnsw:space": "cosine"},
        )
        _current_collection_name = name
    return _collection


def add_documents(chunks: list[Document], collection_name: str = "documents") -> None:
    """Embed chunks and store them in ChromaDB."""
    collection = _get_collection(collection_name)
    texts = [c.page_content for c in chunks]
    metadatas = [c.metadata for c in chunks]
    ids = [str(uuid.uuid4()) for _ in chunks]
    embeddings = embed_texts(texts)
    collection.add(ids=ids, embeddings=embeddings, documents=texts, metadatas=metadatas)


def query(
    question: str,
    top_k: int = TOP_K,
    collection_name: str = "documents",
) -> list[Document]:
    """Return the top-k most similar chunks to the question (cosine similarity)."""
    collection = _get_collection(collection_name)
    count = collection.count()
    if count == 0:
        return []

    results = collection.query(
        query_embeddings=[embed_text(question)],
        n_results=min(top_k, count),
        include=["documents", "metadatas", "distances"],
    )

    docs = []
    for text, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        # ChromaDB cosine distance → similarity: score = 1 - distance
        docs.append(Document(page_content=text, metadata={**meta, "score": round(1 - dist, 4)}))
    return docs


def reset_collection(collection_name: str = "documents") -> None:
    """Drop and recreate the collection  call before ingesting a new PDF."""
    global _collection, _current_collection_name
    client = _get_client()
    try:
        client.delete_collection(collection_name)
    except Exception:
        pass
    _collection = None
    _current_collection_name = None
