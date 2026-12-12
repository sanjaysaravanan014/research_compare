"""Multi-document RAG pipeline with ChromaDB and batch Gemini embeddings.

Implements:
- True batch Gemini embeddings (50 chunks/call) via google-genai SDK
- Fail-fast 25s timeout and max_retries=1 with transparent HTTP error diagnostics
- Thread-safe ChromaDB client caching for Streamlit Cloud SQLite reliability
- Duplicate-skipping ingestion (`doc_id` + `page_count`) with per-batch progress callbacks
- Balanced per-paper retrieval (`retrieve_across_papers`) and strict citation formatting
"""

from __future__ import annotations

import os
import re
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple, Union

import chromadb
from chromadb.config import Settings as ChromaSettings
from google import genai
from google.genai import types

from researchmate.config import (
    DEFAULT_API_TIMEOUT,
    DEFAULT_MAX_RETRIES,
    resolve_gemini_api_key,
    settings,
)
from researchmate.pdf import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    ExtractedDocument,
    ExtractedPage,
    PaperChunk,
    chunk_extracted_document,
    extract_multiple_pdfs,
)

COLLECTION_NAME = "papercompare_papers"
LOCAL_COLLECTION_NAME = "papercompare_papers_local"


def get_active_collection_name() -> str:
    """Return the active ChromaDB collection name for the selected embedding provider."""
    return LOCAL_COLLECTION_NAME if settings.embedding_provider == "local" else COLLECTION_NAME
DEFAULT_EMBED_BATCH_SIZE = 50

_CHROMA_CLIENT_CACHE: Dict[str, chromadb.api.ClientAPI] = {}
_CHROMA_LOCK = threading.Lock()


class RAGError(Exception):
    """Base exception for RAG pipeline errors."""


class MissingAPIKeyError(RAGError):
    """Raised when the Gemini API key is missing."""


class EmbeddingError(RAGError):
    """Raised when embedding generation fails or times out."""


class RetrievalError(RAGError):
    """Raised when vector search fails."""


class GenerationError(RAGError):
    """Raised when LLM synthesis fails or times out."""


def format_citation(paper_title: str, doc_id: str, page: int, section: str) -> str:
    """Format a strict passage citation string."""
    title = (paper_title or doc_id or "Unknown Paper").strip()
    file_id = (doc_id or "unknown.pdf").strip()
    sec = (section or "General").strip()
    return f"[{title} | File: {file_id} | Page {int(page)} | Section {sec}]"


def format_short_citation(paper_title: str, page: int, section: str) -> str:
    """Format an inline finding citation string."""
    title = (paper_title or "Unknown Paper").strip()
    sec = (section or "General").strip()
    return f"[{title}, Page {int(page)}, Section {sec}]"


def _extract_http_status(exc: Exception, raw_msg: str) -> Optional[int]:
    for attr in ("status_code", "code"):
        val = getattr(exc, attr, None)
        if isinstance(val, int) and 100 <= val <= 599:
            return val
    m = re.search(r"\b(400|401|403|404|408|429|500|502|503|504)\b", raw_msg)
    return int(m.group(1)) if m else None


def _extract_retry_delay_seconds(raw_msg: str) -> Optional[float]:
    """Parse server-suggested retry delay from Gemini 429 RESOURCE_EXHAUSTED payloads."""
    m = re.search(r"retry in\s+([0-9]+(?:\.[0-9]+)?)s", raw_msg, flags=re.IGNORECASE)
    if m:
        return float(m.group(1))
    m2 = re.search(r"['\"]retryDelay['\"]\s*:\s*['\"]([0-9]+(?:\.[0-9]+)?)s['\"]", raw_msg)
    if m2:
        return float(m2.group(1))
    return None


def format_actionable_error(
    exc: Exception,
    api_key: Optional[str] = None,
    model_name: Optional[str] = None,
) -> str:
    """Format exceptions transparently with HTTP status, active model, raw error, and fix hint.

    Always redacts any API key before returning text.
    """
    raw_msg = str(exc) or exc.__class__.__name__
    key_to_mask = api_key or resolve_gemini_api_key()
    if key_to_mask and len(key_to_mask) > 4 and key_to_mask in raw_msg:
        raw_msg = raw_msg.replace(key_to_mask, "[REDACTED_API_KEY]")

    msg_lower = raw_msg.lower()
    http_code = _extract_http_status(exc, raw_msg)
    model_tag = f" on model '{model_name}'" if model_name else ""
    code_tag = f"HTTP {http_code}" if http_code else exc.__class__.__name__

    if "api key is not configured" in msg_lower or isinstance(exc, MissingAPIKeyError):
        hint = (
            "Gemini API key is required. Add GEMINI_API_KEY in .env / Streamlit Secrets, "
            "or enter it under 'Session API Key' in the sidebar."
        )
    elif http_code in (401, 403) or any(
        kw in msg_lower
        for kw in (
            "api_key_invalid",
            "api key not valid",
            "unauthenticated",
            "permission_denied",
            "access_token_type_unsupported",
        )
    ):
        hint = (
            "Authentication/permission rejected. Verify your Google AI Studio GEMINI_API_KEY "
            "and confirm the Generative Language API is enabled for that key."
        )
    elif http_code == 429 or "resource_exhausted" in msg_lower or "quota" in msg_lower:
        hint = (
            "Rate limit or quota exceeded (429). Wait ~60s before retrying or upgrade/check "
            "quota in Google AI Studio."
        )
    elif http_code == 404 or "not found" in msg_lower or "model_not_found" in msg_lower:
        hint = (
            "Requested model was not found or is unsupported for this API version. "
            "Select 'gemini-3.5-flash-lite' or 'gemini-2.0-flash' in the sidebar."
        )
    elif http_code in (408, 504) or any(kw in msg_lower for kw in ("deadline", "timed out", "timeout")):
        hint = (
            "Request timed out after 25s. Check your network connection or try with fewer chunks/pages."
        )
    elif http_code in (500, 502, 503) or any(
        kw in msg_lower for kw in ("dns", "nodename", "connecterror", "connectionerror")
    ):
        hint = "Unable to reach Google Gemini servers. Check internet connectivity or retry shortly."
    else:
        hint = "Check your Gemini configuration, PDF input, or network connection."

    return f"{code_tag}{model_tag} — Fix: {hint} | Raw error: {raw_msg}"


def _build_http_options(timeout: float, max_retries: int) -> types.HttpOptions:
    """Build fail-fast google-genai HttpOptions (25s timeout, max_retries=1 for 5xx only)."""
    attempts = max(1, int(max_retries) + 1)
    return types.HttpOptions(
        timeout=int(max(1.0, float(timeout)) * 1000),
        retry_options=types.HttpRetryOptions(
            attempts=attempts,
            initial_delay=0.5,
            max_delay=1.5,
            http_status_codes=[500, 502, 503, 504],
        ),
    )


class GeminiRetrievalEmbeddings:
    """Batch Gemini embedding client using google-genai SDK with fail-fast timeout/retries."""

    def __init__(
        self,
        model: Optional[str] = None,
        google_api_key: Optional[str] = None,
        timeout: float = DEFAULT_API_TIMEOUT,
        max_retries: int = DEFAULT_MAX_RETRIES,
        batch_size: int = DEFAULT_EMBED_BATCH_SIZE,
    ):
        raw_model = model or settings.gemini_embedding_model or "models/gemini-embedding-001"
        if not raw_model.startswith("models/"):
            raw_model = f"models/{raw_model}"

        key = resolve_gemini_api_key(google_api_key)
        if not key:
            raise MissingAPIKeyError(
                "Gemini API key is not configured. Please add GEMINI_API_KEY to .env, Streamlit Secrets, or the sidebar."
            )

        self.model = raw_model
        self.google_api_key = key
        self.timeout = float(timeout)
        self.max_retries = int(max_retries)
        self.batch_size = max(1, min(int(batch_size), 100))
        self._client = genai.Client(
            api_key=self.google_api_key,
            http_options=_build_http_options(self.timeout, self.max_retries),
        )

    def _embed_batch(self, contents: List[str], task_type: Optional[str]) -> List[List[float]]:
        candidate_models = [self.model]
        if self.model != "models/gemini-embedding-001":
            candidate_models.append("models/gemini-embedding-001")

        last_exc: Optional[Exception] = None
        active_model = self.model
        for model_name in candidate_models:
            active_model = model_name
            rate_limit_attempts = 0
            while True:
                try:
                    config = types.EmbedContentConfig(task_type=task_type) if task_type else None
                    resp = self._client.models.embed_content(
                        model=model_name,
                        contents=contents,
                        config=config,
                    )
                    vectors = [list(e.values) for e in (resp.embeddings or [])]
                    if len(vectors) == len(contents):
                        return vectors
                    last_exc = RuntimeError(
                        f"Embedding count mismatch: expected {len(contents)}, received {len(vectors)}."
                    )
                    break
                except Exception as exc:
                    last_exc = exc
                    raw_err = str(exc)
                    err_str = raw_err.lower()
                    code = _extract_http_status(exc, raw_err)

                    is_rate_limit = code == 429 or "429" in err_str or "resource_exhausted" in err_str
                    if is_rate_limit and rate_limit_attempts < 2:
                        retry_delay = _extract_retry_delay_seconds(raw_err)
                        if retry_delay is not None:
                            rate_limit_attempts += 1
                            time.sleep(min(retry_delay + 1.5, 65.0))
                            continue

                    # Fail fast on auth, quota, timeout, or bad request errors
                    if code in (400, 401, 403, 408, 429, 504) or any(
                        kw in err_str
                        for kw in (
                            "401",
                            "403",
                            "429",
                            "unauthenticated",
                            "permission_denied",
                            "resource_exhausted",
                            "api key not valid",
                            "api_key_invalid",
                            "timeout",
                            "timed out",
                        )
                    ):
                        raise EmbeddingError(
                            format_actionable_error(exc, api_key=self.google_api_key, model_name=model_name)
                        ) from exc

                    # If task_type caused an argument error, retry once without task_type
                    if task_type and ("task_type" in err_str or "invalid_argument" in err_str):
                        try:
                            resp = self._client.models.embed_content(
                                model=model_name,
                                contents=contents,
                                config=None,
                            )
                            vectors = [list(e.values) for e in (resp.embeddings or [])]
                            if len(vectors) == len(contents):
                                return vectors
                        except Exception as inner_exc:
                            last_exc = inner_exc

                    if code == 404 or "not found" in err_str:
                        break
                    raise EmbeddingError(
                        format_actionable_error(exc, api_key=self.google_api_key, model_name=model_name)
                    ) from exc

        raise EmbeddingError(
            format_actionable_error(
                last_exc or RuntimeError("Empty embedding response"),
                api_key=self.google_api_key,
                model_name=active_model,
            )
        )

    def embed_documents(
        self,
        texts: List[str],
        progress_callback: Optional[Callable[[int, int, int, int], None]] = None,
    ) -> List[List[float]]:
        """Embed document chunks in batches of 50 per API call."""
        if not texts:
            return []
        total_chunks = len(texts)
        total_batches = (total_chunks + self.batch_size - 1) // self.batch_size
        all_vectors: List[List[float]] = []

        for batch_idx, start in enumerate(range(0, total_chunks, self.batch_size), start=1):
            batch = texts[start : start + self.batch_size]
            vectors = self._embed_batch(batch, task_type="RETRIEVAL_DOCUMENT")
            all_vectors.extend(vectors)
            if progress_callback:
                progress_callback(batch_idx, total_batches, len(all_vectors), total_chunks)

        return all_vectors

    def embed_query(self, text: str) -> List[float]:
        """Embed a search query using RETRIEVAL_QUERY task type."""
        vectors = self._embed_batch([text], task_type="RETRIEVAL_QUERY")
        return vectors[0]


class LocalOnnxEmbeddings:
    """Offline local embedding client backed by ChromaDB's ONNX all-MiniLM-L6-v2 model."""

    def __init__(self, batch_size: int = 64):
        from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

        self.model = "local/all-MiniLM-L6-v2"
        self.batch_size = max(1, int(batch_size))
        self._fn = DefaultEmbeddingFunction()

    def embed_documents(
        self,
        texts: List[str],
        progress_callback: Optional[Callable[[int, int, int, int], None]] = None,
    ) -> List[List[float]]:
        if not texts:
            return []
        total_chunks = len(texts)
        total_batches = (total_chunks + self.batch_size - 1) // self.batch_size
        all_vectors: List[List[float]] = []

        for batch_idx, start in enumerate(range(0, total_chunks, self.batch_size), start=1):
            batch = texts[start : start + self.batch_size]
            vectors = [list(map(float, vec)) for vec in self._fn(batch)]
            all_vectors.extend(vectors)
            if progress_callback:
                progress_callback(batch_idx, total_batches, len(all_vectors), total_chunks)

        return all_vectors

    def embed_query(self, text: str) -> List[float]:
        vectors = self._fn([text])
        return list(map(float, vectors[0]))


def get_embedding_function(
    api_key: Optional[str] = None,
    timeout: float = DEFAULT_API_TIMEOUT,
    max_retries: int = DEFAULT_MAX_RETRIES,
    provider: Optional[str] = None,
) -> Union[GeminiRetrievalEmbeddings, LocalOnnxEmbeddings]:
    """Instantiate the active retrieval embedding client (local ONNX or Gemini)."""
    active_provider = (provider or settings.embedding_provider or "gemini").strip().lower()
    if active_provider == "local":
        return LocalOnnxEmbeddings()

    resolved_key = resolve_gemini_api_key(api_key)
    if not resolved_key:
        raise MissingAPIKeyError(
            "Gemini API key is not configured. Please set GEMINI_API_KEY in .env, Streamlit Secrets, or the sidebar."
        )
    return GeminiRetrievalEmbeddings(
        model=settings.gemini_embedding_model,
        google_api_key=resolved_key,
        timeout=timeout,
        max_retries=max_retries,
        batch_size=DEFAULT_EMBED_BATCH_SIZE,
    )


def _is_writable_dir(path: str) -> bool:
    try:
        os.makedirs(path, exist_ok=True)
        probe = os.path.join(path, ".write_probe")
        with open(probe, "w", encoding="utf-8") as fh:
            fh.write("ok")
        os.remove(probe)
        return True
    except Exception:
        return False


def get_chroma_client(persist_dir: Optional[str] = None) -> chromadb.api.ClientAPI:
    """Return a cached thread-safe ChromaDB PersistentClient with writable-path fallback."""
    target_dir = persist_dir or settings.chroma_dir or "./chroma_db"
    abs_dir = os.path.abspath(target_dir)

    with _CHROMA_LOCK:
        if abs_dir in _CHROMA_CLIENT_CACHE:
            return _CHROMA_CLIENT_CACHE[abs_dir]

        for candidate in (abs_dir, "/tmp/papercompare_chroma_db"):
            if _is_writable_dir(candidate):
                if candidate in _CHROMA_CLIENT_CACHE:
                    return _CHROMA_CLIENT_CACHE[candidate]
                try:
                    client = chromadb.PersistentClient(
                        path=candidate,
                        settings=ChromaSettings(anonymized_telemetry=False),
                    )
                    _CHROMA_CLIENT_CACHE[candidate] = client
                    _CHROMA_CLIENT_CACHE[abs_dir] = client
                    return client
                except Exception:
                    continue

        if "__ephemeral__" not in _CHROMA_CLIENT_CACHE:
            _CHROMA_CLIENT_CACHE["__ephemeral__"] = chromadb.EphemeralClient(
                settings=ChromaSettings(anonymized_telemetry=False)
            )
        return _CHROMA_CLIENT_CACHE["__ephemeral__"]


def get_collection(
    client: Optional[chromadb.api.ClientAPI] = None,
    collection_name: Optional[str] = None,
    persist_dir: Optional[str] = None,
) -> chromadb.Collection:
    """Initialize or load the ChromaDB cosine-similarity collection."""
    chroma_client = client or get_chroma_client(persist_dir=persist_dir)
    target_name = collection_name or get_active_collection_name()
    return chroma_client.get_or_create_collection(
        name=target_name,
        metadata={"hnsw:space": "cosine"},
    )


def clear_collection(
    client: Optional[chromadb.api.ClientAPI] = None,
    collection_name: Optional[str] = None,
    persist_dir: Optional[str] = None,
    collection: Optional[chromadb.Collection] = None,
) -> chromadb.Collection:
    """Delete all items or recreate the ChromaDB collection to remove all indexed papers."""
    if collection is not None and client is None:
        existing = collection.get(include=[])
        ids = existing.get("ids") or []
        if ids:
            collection.delete(ids=ids)
        return collection

    chroma_client = client or get_chroma_client(persist_dir=persist_dir)
    target_name = collection_name or get_active_collection_name()
    try:
        chroma_client.delete_collection(name=target_name)
    except Exception:
        pass
    return get_collection(client=chroma_client, collection_name=target_name)


def get_collection_inventory(
    collection: Optional[chromadb.Collection] = None,
    client: Optional[chromadb.api.ClientAPI] = None,
    collection_name: Optional[str] = None,
) -> Dict[str, List[Dict[str, Any]]]:
    """Return an accurate inventory of all currently indexed papers."""
    target_name = collection_name or get_active_collection_name()
    col = collection or get_collection(client=client, collection_name=target_name)
    data = col.get(include=["metadatas"])
    metadatas = data.get("metadatas") or []

    papers_by_id: Dict[str, Dict[str, Any]] = {}
    for meta in metadatas:
        if not meta:
            continue
        doc_id = str(meta.get("doc_id") or meta.get("filename") or "unknown.pdf")
        paper_title = str(meta.get("paper_title") or doc_id)
        page_num = int(meta.get("page") or 0)
        stored_page_count = int(meta.get("page_count") or 0)

        if doc_id not in papers_by_id:
            papers_by_id[doc_id] = {
                "doc_id": doc_id,
                "paper_title": paper_title,
                "page_count": stored_page_count,
                "chunk_count": 0,
                "_max_page": 0,
            }

        entry = papers_by_id[doc_id]
        entry["chunk_count"] += 1
        entry["_max_page"] = max(entry["_max_page"], page_num)
        if stored_page_count > entry["page_count"]:
            entry["page_count"] = stored_page_count

    indexed_papers: List[Dict[str, Any]] = []
    for doc_id in sorted(papers_by_id.keys()):
        entry = papers_by_id[doc_id]
        page_count = entry["page_count"] or entry["_max_page"]
        indexed_papers.append(
            {
                "doc_id": entry["doc_id"],
                "paper_title": entry["paper_title"],
                "page_count": int(page_count),
                "chunk_count": int(entry["chunk_count"]),
            }
        )

    return {"indexed_papers": indexed_papers}


def _is_doc_already_indexed(
    collection: chromadb.Collection,
    doc: ExtractedDocument,
) -> Tuple[bool, int, Set[str]]:
    """Check if doc_id with matching page_count is already stored in ChromaDB."""
    existing = collection.get(where={"doc_id": doc.doc_id}, include=["metadatas"])
    existing_ids: Set[str] = set(existing.get("ids") or [])
    if not existing_ids:
        return False, 0, existing_ids

    metas = existing.get("metadatas") or []
    stored_pages = {int(m.get("page_count") or 0) for m in metas if m}
    if doc.page_count in stored_pages:
        return True, len(existing_ids), existing_ids

    return False, len(existing_ids), existing_ids


def index_extracted_documents(
    documents: Sequence[ExtractedDocument],
    collection: Optional[chromadb.Collection] = None,
    embedding_function: Optional[Any] = None,
    force_reindex: bool = False,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    progress_callback: Optional[Callable[[str, str, float], None]] = None,
    on_progress: Optional[Callable[[str, str, float], None]] = None,
) -> Dict[str, Any]:
    """Chunk, batch-embed (50 chunks/call), and store ExtractedDocument objects in ChromaDB."""
    if not documents:
        raise RAGError("No extracted PDF documents provided for indexing.")

    cb = progress_callback or on_progress
    col = collection or get_collection()
    ef = embedding_function or get_embedding_function()
    t0 = time.perf_counter()

    def report(stage: str, message: str) -> None:
        if cb:
            cb(stage, message, time.perf_counter() - t0)

    indexed_papers: List[Dict[str, Any]] = []
    total_chunks_added = 0
    skipped_papers = 0

    for idx, doc in enumerate(documents, start=1):
        already_indexed, existing_count, existing_ids = _is_doc_already_indexed(col, doc)
        if not force_reindex and already_indexed:
            skipped_papers += 1
            report(
                "skip",
                f"[{idx}/{len(documents)}] Already indexed '{doc.doc_id}' ({doc.page_count} pages, {existing_count} chunks) — skipped re-embedding.",
            )
            indexed_papers.append(
                {
                    "doc_id": doc.doc_id,
                    "paper_title": doc.paper_title,
                    "page_count": doc.page_count,
                    "chunk_count": existing_count,
                    "status": "Already indexed",
                }
            )
            continue

        report("chunking", f"[{idx}/{len(documents)}] Chunking '{doc.doc_id}' ({doc.page_count} pages)...")
        chunks: List[PaperChunk] = chunk_extracted_document(
            doc,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        if not chunks:
            raise RAGError(f"No readable text chunks produced for '{doc.doc_id}'.")

        expected_ids = [c.chunk_id for c in chunks]
        if existing_ids:
            col.delete(ids=list(existing_ids))

        texts = [c.text for c in chunks]
        metadatas = [c.to_metadata() for c in chunks]

        def _on_batch(batch_num: int, total_batches: int, done: int, total: int) -> None:
            report(
                "embedding",
                f"[{idx}/{len(documents)}] Embedded batch {batch_num}/{total_batches} ({done}/{total} chunks) for '{doc.doc_id}'.",
            )

        report(
            "embedding",
            f"[{idx}/{len(documents)}] Starting batch embedding ({len(chunks)} chunks) for '{doc.doc_id}'...",
        )
        try:
            # Support both our batch progress_callback and minimal 1-arg mock embedders
            try:
                vectors = ef.embed_documents(texts, progress_callback=_on_batch)
            except TypeError:
                vectors = ef.embed_documents(texts)
                _on_batch(1, 1, len(texts), len(texts))
        except EmbeddingError:
            raise
        except Exception as exc:
            raise EmbeddingError(
                format_actionable_error(exc, model_name=getattr(ef, "model", settings.gemini_embedding_model))
            ) from exc

        col.add(
            ids=expected_ids,
            documents=texts,
            metadatas=metadatas,
            embeddings=vectors,
        )
        total_chunks_added += len(chunks)
        indexed_papers.append(
            {
                "doc_id": doc.doc_id,
                "paper_title": doc.paper_title,
                "page_count": doc.page_count,
                "chunk_count": len(chunks),
                "status": "indexed",
            }
        )

    report("complete", f"Processed {len(documents)} paper(s) in {time.perf_counter() - t0:.1f}s.")
    return {
        "papers": indexed_papers,
        "total_chunks_added": total_chunks_added,
        "skipped_papers": skipped_papers,
    }


def index_papers(
    files: Sequence[Union[Tuple[str, Union[bytes, str]], Any]],
    collection: Optional[chromadb.Collection] = None,
    embedding_function: Optional[Any] = None,
    force_reindex: bool = False,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    progress_callback: Optional[Callable[[str, str, float], None]] = None,
    on_progress: Optional[Callable[[str, str, float], None]] = None,
) -> Dict[str, Any]:
    """Extract and index multiple PDF files into ChromaDB."""
    extracted_docs = extract_multiple_pdfs(files)
    return index_extracted_documents(
        documents=extracted_docs,
        collection=collection,
        embedding_function=embedding_function,
        force_reindex=force_reindex,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        progress_callback=progress_callback or on_progress,
    )


def retrieve_across_papers(
    query: str,
    top_k_per_paper: int = 3,
    collection: Optional[chromadb.Collection] = None,
    embedding_function: Optional[Any] = None,
    doc_ids: Optional[Sequence[str]] = None,
) -> List[Dict[str, Any]]:
    """Retrieve balanced evidence across every indexed paper in ChromaDB."""
    if not query or not query.strip():
        return []

    col = collection or get_collection()
    inventory = get_collection_inventory(collection=col)["indexed_papers"]
    if not inventory:
        return []

    chunk_counts = {item["doc_id"]: item["chunk_count"] for item in inventory}
    target_doc_ids = (
        [d for d in doc_ids if d in chunk_counts]
        if doc_ids is not None
        else [item["doc_id"] for item in inventory]
    )
    if not target_doc_ids:
        return []

    ef = embedding_function or get_embedding_function()
    try:
        query_vector = ef.embed_query(query.strip())
    except EmbeddingError:
        raise
    except Exception as exc:
        raise RetrievalError(
            format_actionable_error(exc, model_name=getattr(ef, "model", settings.gemini_embedding_model))
        ) from exc

    results: List[Dict[str, Any]] = []
    seen_chunk_ids: Set[str] = set()

    for doc_id in target_doc_ids:
        available = chunk_counts.get(doc_id, 0)
        if available <= 0:
            continue
        n_results = min(max(1, int(top_k_per_paper)), available)

        try:
            raw = col.query(
                query_embeddings=[query_vector],
                n_results=n_results,
                where={"doc_id": doc_id},
                include=["documents", "metadatas", "distances"],
            )
        except Exception as exc:
            raise RetrievalError(
                f"Vector retrieval failed for '{doc_id}': {format_actionable_error(exc)}"
            ) from exc

        ids_list = (raw.get("ids") or [[]])[0]
        docs_list = (raw.get("documents") or [[]])[0]
        metas_list = (raw.get("metadatas") or [[]])[0]
        dists_list = (raw.get("distances") or [[]])[0]

        for idx, text in enumerate(docs_list):
            meta = metas_list[idx] if idx < len(metas_list) and metas_list[idx] else {}
            chunk_id = str(meta.get("chunk_id") or (ids_list[idx] if idx < len(ids_list) else f"{doc_id}_{idx}"))
            if chunk_id in seen_chunk_ids:
                continue
            seen_chunk_ids.add(chunk_id)

            paper_title = str(meta.get("paper_title") or doc_id)
            page = int(meta.get("page") or 1)
            section = str(meta.get("section") or "General")
            dist = float(dists_list[idx]) if idx < len(dists_list) and dists_list[idx] is not None else 1.0
            score = round(max(0.0, 1.0 - dist), 4)

            results.append(
                {
                    "doc_id": doc_id,
                    "paper_title": paper_title,
                    "page": page,
                    "section": section,
                    "chunk_id": chunk_id,
                    "text": text,
                    "score": score,
                    "citation": format_citation(paper_title, doc_id, page, section),
                }
            )

    return results


def format_evidence_for_prompt(evidence: Sequence[Dict[str, Any]]) -> str:
    """Format structured retrieved evidence records for LLM prompts."""
    if not evidence:
        return ""
    blocks = []
    for item in evidence:
        citation = item.get("citation") or format_citation(
            item.get("paper_title", ""),
            item.get("doc_id", ""),
            item.get("page", 1),
            item.get("section", "General"),
        )
        score = item.get("score", 0.0)
        blocks.append(f"{citation} (relevance={score:.3f})\n{item.get('text', '').strip()}")
    return "\n\n---\n\n".join(blocks)


def split_pages_into_chunks(
    pages: List[ExtractedPage],
    filename: str,
    paper_title: Optional[str] = None,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> List[PaperChunk]:
    """Compatibility helper to chunk ExtractedPage objects into PaperChunk instances."""
    doc = ExtractedDocument(
        doc_id=os.path.basename(filename) or "document.pdf",
        paper_title=paper_title or os.path.splitext(os.path.basename(filename))[0],
        page_count=len(pages),
        pages=pages,
    )
    return chunk_extracted_document(doc, chunk_size=chunk_size, chunk_overlap=chunk_overlap)


def verify_api_key(
    api_key: Optional[str] = None,
    llm_model: Optional[str] = None,
    embedding_model: Optional[str] = None,
) -> Dict[str, Any]:
    """Run fast 1-token LLM and 1-string embedding checks against active Gemini models."""
    resolved_key = resolve_gemini_api_key(api_key)
    target_llm = llm_model or settings.gemini_model
    target_emb = embedding_model or settings.gemini_embedding_model

    if not resolved_key:
        err = "Missing API key — enter GEMINI_API_KEY in Session API Key, .env, or Streamlit Secrets."
        return {
            "llm_ok": False,
            "llm_model": target_llm,
            "llm_detail": err,
            "embedding_ok": False,
            "embedding_model": target_emb,
            "embedding_detail": err,
        }

    # 1. Test LLM 1-token call
    llm_ok = False
    llm_detail = ""
    try:
        client = genai.Client(
            api_key=resolved_key,
            http_options=_build_http_options(DEFAULT_API_TIMEOUT, DEFAULT_MAX_RETRIES),
        )
        resp = client.models.generate_content(
            model=target_llm,
            contents="ok",
            config=types.GenerateContentConfig(max_output_tokens=4, temperature=0.0),
        )
        llm_ok = bool(resp)
        llm_detail = f"Connected ({target_llm})"
    except Exception as exc:
        llm_detail = format_actionable_error(exc, api_key=resolved_key, model_name=target_llm)

    # 2. Test embedding call
    emb_ok = False
    emb_detail = ""
    try:
        emb_client = GeminiRetrievalEmbeddings(
            model=target_emb,
            google_api_key=resolved_key,
            timeout=DEFAULT_API_TIMEOUT,
            max_retries=DEFAULT_MAX_RETRIES,
        )
        vec = emb_client.embed_query("ping")
        emb_ok = bool(vec and len(vec) > 0)
        emb_detail = f"Connected ({target_emb}, dim={len(vec)})"
    except Exception as exc:
        emb_detail = format_actionable_error(exc, api_key=resolved_key, model_name=target_emb)

    return {
        "llm_ok": llm_ok,
        "llm_model": target_llm,
        "llm_detail": llm_detail,
        "embedding_ok": emb_ok,
        "embedding_model": target_emb,
        "embedding_detail": emb_detail,
    }
