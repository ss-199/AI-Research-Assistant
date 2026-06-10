from langchain_core.documents import Document
from src.vector_store import query as vector_query
from src.llm import generate_response
from src.config import TOP_K, SIMILARITY_THRESHOLD, MEMORY_SIZE


def _format_context(chunks: list[Document]) -> str:
    parts = []
    for chunk in chunks:
        source = chunk.metadata.get("source", "unknown")
        page = chunk.metadata.get("page", "?")
        parts.append(f"[Source: {source}, Page {page}]\n{chunk.page_content}")
    return "\n\n---\n\n".join(parts)


def _format_history(history: list[dict]) -> str:
    lines = []
    for exchange in history[-MEMORY_SIZE:]:
        lines.append(f"User: {exchange['question']}")
        lines.append(f"Assistant: {exchange['answer']}")
    return "\n".join(lines)


def _build_prompt(question: str, context: str, history: str) -> str:
    history_block = f"\nConversation history:\n{history}\n" if history else ""
    return (
        "You are a research assistant. Answer the user's question based ONLY on the "
        "provided context. Cite the source page for each claim like (Page X). "
        "If the context lacks enough information, say so clearly.\n"
        f"{history_block}\n"
        f"Context:\n{context}\n\n"
        f"Question: {question}\n\n"
        "Answer:"
    )


def answer(
    question: str,
    history: list[dict] | None = None,
    top_k: int = TOP_K,
    similarity_threshold: float = SIMILARITY_THRESHOLD,
    collection_name: str = "documents",
) -> dict:
    """Run the full RAG pipeline for one turn.

    Returns a dict with:
      - answer:   LLM response string
      - sources:  list of {source, page, score} dicts
      - chunks:   the raw Document objects used as context
    """
    if history is None:
        history = []

    chunks = vector_query(question, top_k=top_k, collection_name=collection_name)

    # Filter by similarity threshold; fall back to all results if nothing passes
    filtered = [c for c in chunks if c.metadata.get("score", 0) >= similarity_threshold]
    if not filtered:
        filtered = chunks

    context = _format_context(filtered)
    history_text = _format_history(history)
    prompt = _build_prompt(question, context, history_text)
    response_text = generate_response(prompt)

    sources = [
        {
            "source": c.metadata.get("source", "unknown"),
            "page": c.metadata.get("page", "?"),
            "score": c.metadata.get("score", 0),
        }
        for c in filtered
    ]

    return {"answer": response_text, "sources": sources, "chunks": filtered}
