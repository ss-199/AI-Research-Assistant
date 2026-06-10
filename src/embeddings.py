from sentence_transformers import SentenceTransformer
from src.config import EMBEDDING_MODEL

_model: SentenceTransformer | None = None


def _get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        _model = SentenceTransformer(EMBEDDING_MODEL)
    return _model


def embed_text(text: str) -> list[float]:
    """Embed a single string into a 384 dimensional vector.
    This isn't a vector I determine vector size will depend on the model used like for me it's MiniLM"""
    return _get_model().encode(text, convert_to_numpy=True).tolist()


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Batchembed a list of strings.,"""
    return _get_model().encode(texts, convert_to_numpy=True).tolist()
