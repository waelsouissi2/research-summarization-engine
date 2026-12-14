"""LLM client factory adapted to free-tier Google Gemini."""

import os
from pathlib import Path
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

# Load local .env first, then fall back to parent .env if present
_local_env = Path(__file__).resolve().parent / ".env"
_parent_env = Path(__file__).resolve().parent.parent / ".env"
if _local_env.exists():
    load_dotenv(dotenv_path=_local_env, override=True)
elif _parent_env.exists():
    load_dotenv(dotenv_path=_parent_env, override=True)

DEFAULT_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")


def get_llm(model_name: str = DEFAULT_MODEL):
    """Instantiate and return a ChatGoogleGenerativeAI client."""
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError(
            "Missing GEMINI_API_KEY / GOOGLE_API_KEY. Set it in your .env file."
        )
    return ChatGoogleGenerativeAI(model=model_name, google_api_key=api_key)
