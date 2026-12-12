"""Application settings and dynamic configuration with robust defaults and model normalization."""

from __future__ import annotations

import os
from typing import Optional
from dotenv import load_dotenv

load_dotenv()

# Valid and verified Gemini model names
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
DEFAULT_EMBEDDING_MODEL = "models/gemini-embedding-001"
DEFAULT_EMBEDDING_PROVIDER = "gemini"
DEFAULT_CHROMA_DIR = "./chroma_db"
DEFAULT_API_TIMEOUT = 25.0
DEFAULT_MAX_RETRIES = 1

_PLACEHOLDER_VALUES = (
    "",
    "your_api_key_here",
    "your_gemini_api_key_here",
    "replace-with-your-gemini-api-key",
)

MODEL_FALLBACKS = [
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
    "gemini-3.5-flash",
    "gemini-2.0-flash",
    "gemini-1.5-flash",
]


def _is_valid_secret(value: Optional[str]) -> bool:
    return bool(value and str(value).strip() and str(value).strip() not in _PLACEHOLDER_VALUES)


def normalize_model_name(model_name: Optional[str]) -> str:
    """Normalize model names and map invalid or deprecated names to stable equivalents."""
    if not model_name or not model_name.strip():
        return DEFAULT_GEMINI_MODEL

    clean = model_name.strip()
    if clean.startswith("models/"):
        clean = clean[len("models/") :]
    if clean in ("gemini-2.5-flash", "gemini-2.5-flash-lite"):
        return "gemini-3.5-flash-lite"
    return clean


def normalize_embedding_model_name(emb_name: Optional[str]) -> str:
    """Ensure standard Google embedding model format with models/ prefix."""
    if not emb_name or not emb_name.strip():
        return DEFAULT_EMBEDDING_MODEL

    clean = emb_name.strip()
    if not clean.startswith("models/"):
        return f"models/{clean}"
    return clean


def get_secret(name: str, default: Optional[str] = None) -> Optional[str]:
    """Read a setting from Streamlit session state, Streamlit secrets, or environment variables.

    Session state always takes highest precedence so UI updates take effect immediately
    across both embeddings and all LangGraph agents without requiring a page reload.
    """
    try:
        import streamlit as st
        from streamlit.runtime import exists as st_runtime_exists

        if st_runtime_exists():
            if hasattr(st, "session_state"):
                session_candidates = [
                    st.session_state.get(f"user_{name.lower()}"),
                    st.session_state.get(name),
                ]
                if name == "GEMINI_API_KEY":
                    session_candidates.append(st.session_state.get("sidebar_api_key_input"))
                for candidate in session_candidates:
                    if _is_valid_secret(candidate):
                        return str(candidate).strip()
            try:
                val = st.secrets.get(name)
                if _is_valid_secret(val):
                    return str(val).strip()
            except Exception:
                pass
    except Exception:
        pass

    env_val = os.getenv(name)
    if _is_valid_secret(env_val):
        return str(env_val).strip()

    return default


def resolve_gemini_api_key(explicit_key: Optional[str] = None) -> Optional[str]:
    """Resolve the active Gemini API key from explicit arg, session state, secrets, or env."""
    if _is_valid_secret(explicit_key):
        return str(explicit_key).strip()
    val = get_secret("GEMINI_API_KEY")
    return val if _is_valid_secret(val) else None


class Settings:
    """Dynamic settings wrapper ensuring changes in session state or secrets reflect immediately."""

    @property
    def gemini_api_key(self) -> Optional[str]:
        return resolve_gemini_api_key()

    @property
    def gemini_model(self) -> str:
        raw = get_secret("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)
        return normalize_model_name(raw)

    @property
    def gemini_embedding_model(self) -> str:
        raw = get_secret("GEMINI_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)
        return normalize_embedding_model_name(raw)

    @property
    def embedding_provider(self) -> str:
        raw = (get_secret("EMBEDDING_PROVIDER", DEFAULT_EMBEDDING_PROVIDER) or DEFAULT_EMBEDDING_PROVIDER).strip().lower()
        return "local" if raw == "local" else "gemini"

    @property
    def chroma_dir(self) -> str:
        return get_secret("CHROMA_DIR", DEFAULT_CHROMA_DIR) or DEFAULT_CHROMA_DIR

    @property
    def api_timeout(self) -> float:
        return DEFAULT_API_TIMEOUT

    @property
    def max_retries(self) -> int:
        return DEFAULT_MAX_RETRIES


settings = Settings()
