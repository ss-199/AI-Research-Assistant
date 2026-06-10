import os
from dotenv import load_dotenv

load_dotenv()

_PLACEHOLDER = "Dear_user_put_your_gemini_api_key_here"


def _api_key() -> str:
    return os.getenv("API_KEY_FOR_MODEL", "")


def _key_is_set() -> bool:
    key = _api_key()
    return bool(key) and key != _PLACEHOLDER


def generate_response(prompt: str) -> str:
    """Send prompt to Gemini cuz its free and return the text response.

    Returns a helpful stub when API_KEY_FOR_MODEL is not configured so the
    rest of the pipeline (like loading, chunking, retrieval) can still be tested
    without a valid key. B4 I had GPT, now it's Gemini.
    """
    if not _key_is_set():
        return (
            "[LLM not configured] Set API_KEY_FOR_MODEL to your Gemini key in .env "
            "to enable answer generation. If retrieval is working check the Sources "
            "section to see the relevant chunks that were found."
        )

    from langchain_google_genai import ChatGoogleGenerativeAI
    from src.config import LLM_MODEL

    llm = ChatGoogleGenerativeAI(
        model=LLM_MODEL,
        google_api_key=_api_key(),
        temperature=0.3,
    )
    return llm.invoke(prompt).content
