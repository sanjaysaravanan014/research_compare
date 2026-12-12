"""Comprehensive automated test suite for PaperCompare AI."""

from __future__ import annotations

import hashlib
import io
import os
from typing import Any, Dict, List

import chromadb
from chromadb.config import Settings as ChromaSettings
import pymupdf
import pytest

from researchmate.agents.graph import run_comparison_pipeline
from researchmate.config import (
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_GEMINI_MODEL,
    normalize_embedding_model_name,
    normalize_model_name,
)
from researchmate.pdf import (
    EmptyPDFError,
    InvalidPDFError,
    chunk_extracted_document,
    detect_section_heading,
    extract_multiple_pdfs,
)
from researchmate.rag import (
    clear_collection,
    format_actionable_error,
    format_citation,
    get_collection_inventory,
    index_extracted_documents,
    retrieve_across_papers,
)


class DeterministicHashEmbeddings:
    """Fast, offline deterministic embedding function for reproducible tests."""

    def __init__(self, dim: int = 32):
        self.dim = dim

    def _vec(self, text: str) -> List[float]:
        # Bag-of-words hashed projection so semantically overlapping words score closer
        vec = [0.0] * self.dim
        tokens = [t.strip(".,:;()[]").lower() for t in text.split() if t.strip()]
        if not tokens:
            vec[0] = 1.0
            return vec
        for tok in tokens:
            digest = hashlib.sha256(tok.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:2], "big") % self.dim
            sign = 1.0 if digest[2] % 2 == 0 else -1.0
            vec[idx] += sign
        norm = sum(v * v for v in vec) ** 0.5
        if norm == 0.0:
            vec[0] = 1.0
            return vec
        return [v / norm for v in vec]

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> List[float]:
        return self._vec(text)


def _make_pdf_bytes(title: str, page_texts: List[str]) -> bytes:
    """Create an in-memory multi-page PDF with realistic headings and body text."""
    doc = pymupdf.open()
    for idx, body in enumerate(page_texts):
        page = doc.new_page()
        y = 72
        if idx == 0:
            page.insert_text((50, y), title, fontsize=16)
            y += 32
        for line in body.splitlines():
            page.insert_text((50, y), line, fontsize=11)
            y += 16
    buf = io.BytesIO()
    doc.save(buf)
    doc.close()
    return buf.getvalue()


def _ephemeral_collection(name: str):
    client = chromadb.EphemeralClient(settings=ChromaSettings(anonymized_telemetry=False))
    try:
        client.delete_collection(name=name)
    except Exception:
        pass
    return client, client.get_or_create_collection(name=name, metadata={"hnsw:space": "cosine"})


class TestConfigAndErrors:
    def test_model_and_embedding_normalization(self):
        assert normalize_model_name(None) == DEFAULT_GEMINI_MODEL
        assert normalize_model_name("gemini-2.5-flash") == "gemini-3.5-flash-lite"
        assert normalize_embedding_model_name(None) == DEFAULT_EMBEDDING_MODEL
        assert normalize_embedding_model_name("gemini-embedding-001") == "models/gemini-embedding-001"

    def test_error_redaction(self):
        secret = "AIzaSyTestSecretKey98765"
        msg = format_actionable_error(Exception(f"Bad request with {secret}"), api_key=secret)
        assert secret not in msg
        assert "[REDACTED_API_KEY]" in msg


class TestMultiPDFIngestion:
    """Test 1 — Multi-PDF Ingestion."""

    def test_multi_pdf_extraction_and_chunk_metadata(self):
        pdf_a = _make_pdf_bytes(
            "Retrieval-Augmented Generation Study",
            [
                "Abstract\nRAG combines parametric seq2seq memory with non-parametric Wikipedia retrieval.\n1. Introduction\nOpen-domain QA benefits from explicit retrieval.",
                "3. Methodology\nWe marginalize over top-k passages using DPR dense retrieval.\n4. Experiments\nOn Natural Questions, RAG achieves 44.5 Exact Match.",
            ],
        )
        pdf_b = _make_pdf_bytes(
            "Hypothetical Document Embeddings",
            [
                "Abstract\nHyDE generates hypothetical documents via InstructGPT without relevance labels.\n1. Introduction\nZero-shot dense retrieval with Contriever.",
                "4. Experiments\nEvaluated on MS MARCO and TREC DL19 with nDCG@10 of 61.3.",
            ],
        )

        docs = extract_multiple_pdfs([("rag.pdf", pdf_a), ("hyde.pdf", pdf_b)])
        assert len(docs) == 2
        assert docs[0].doc_id == "rag.pdf"
        assert docs[1].doc_id == "hyde.pdf"
        assert "Retrieval-Augmented" in docs[0].paper_title
        assert "Hypothetical Document" in docs[1].paper_title
        assert docs[0].pages[0].page_number == 1
        assert docs[0].pages[1].page_number == 2

        chunks_a = chunk_extracted_document(docs[0], chunk_size=220, chunk_overlap=40)
        assert len(chunks_a) >= 2
        sections_seen = {c.section for c in chunks_a}
        assert any("Methodology" in s or "Experiments" in s for s in sections_seen)
        for c in chunks_a:
            meta = c.to_metadata()
            assert meta["doc_id"] == "rag.pdf"
            assert meta["paper_title"] == docs[0].paper_title
            assert meta["page"] in (1, 2)
            assert meta["section"]
            assert meta["chunk_id"].startswith("rag.pdf::p")

    def test_empty_and_invalid_pdfs_raise(self):
        with pytest.raises(EmptyPDFError):
            extract_multiple_pdfs([("empty.pdf", b"")])
        with pytest.raises(InvalidPDFError):
            extract_multiple_pdfs([("bad.pdf", b"not a pdf")])

    def test_section_heading_detection(self):
        assert detect_section_heading("Abstract") == "Abstract"
        assert detect_section_heading("1. Introduction") == "1. Introduction"
        assert detect_section_heading("3.2 Training Details") == "3.2 Training Details"
        assert detect_section_heading("2019. Latent retrieval paper title.") is None


class TestBalancedRetrieval:
    """Test 2 — Balanced Retrieval."""

    def test_balanced_retrieval_prevents_long_paper_domination(self):
        # One long 12-page paper vs two short 2-page papers
        long_pages = [
            f"3. Methodology\nPage {i} dense retrieval retrieval benchmark QA Natural Questions DPR accuracy."
            for i in range(1, 13)
        ]
        short1_pages = [
            "Abstract\nHyDE zero-shot dense retrieval without relevance labels Contriever.",
            "4. Experiments\nHyDE evaluates TREC DL19 nDCG@10 retrieval benchmark.",
        ]
        short2_pages = [
            "Abstract\nSelf-RAG uses reflection tokens for adaptive retrieval and self-critique.",
            "4. Experiments\nSelf-RAG evaluates PopQA and TriviaQA benchmarks.",
        ]

        docs = extract_multiple_pdfs(
            [
                ("long_rag.pdf", _make_pdf_bytes("Long RAG Paper", long_pages)),
                ("short_hyde.pdf", _make_pdf_bytes("Short HyDE Paper", short1_pages)),
                ("short_selfrag.pdf", _make_pdf_bytes("Short Self-RAG Paper", short2_pages)),
            ]
        )

        client, col = _ephemeral_collection("test_balanced_retrieval")
        ef = DeterministicHashEmbeddings()
        index_extracted_documents(docs, collection=col, embedding_function=ef, chunk_size=120, chunk_overlap=20)

        inv = get_collection_inventory(collection=col)
        assert len(inv["indexed_papers"]) == 3
        counts_by_doc = {p["doc_id"]: p["chunk_count"] for p in inv["indexed_papers"]}
        assert counts_by_doc["long_rag.pdf"] >= 10
        assert counts_by_doc["short_hyde.pdf"] >= 2

        evidence = retrieve_across_papers(
            "dense retrieval benchmark evaluation",
            top_k_per_paper=4,
            collection=col,
            embedding_function=ef,
        )
        per_paper = {}
        chunk_ids = []
        for item in evidence:
            per_paper[item["doc_id"]] = per_paper.get(item["doc_id"], 0) + 1
            chunk_ids.append(item["chunk_id"])
            assert item["citation"] == format_citation(
                item["paper_title"], item["doc_id"], item["page"], item["section"]
            )

        # Long paper capped at 4; short papers both represented
        assert per_paper["long_rag.pdf"] == 4
        assert per_paper["short_hyde.pdf"] >= 2
        assert per_paper["short_selfrag.pdf"] >= 2
        # No duplicate chunks
        assert len(chunk_ids) == len(set(chunk_ids))

        # Verify clear_collection empties inventory
        cleared_col = clear_collection(client=client, collection_name="test_balanced_retrieval")
        assert get_collection_inventory(collection=cleared_col)["indexed_papers"] == []


def _seed_sample_collection(name: str):
    docs = extract_multiple_pdfs(
        [
            (
                "rag.pdf",
                _make_pdf_bytes(
                    "RAG Paper",
                    [
                        "Abstract\nRAG uses BART-large with DPR retrieval over Wikipedia.",
                        "4. Experiments\nRAG-Sequence achieves 44.5 Exact Match on Natural Questions.",
                    ],
                ),
            ),
            (
                "hyde.pdf",
                _make_pdf_bytes(
                    "HyDE Paper",
                    [
                        "Abstract\nHyDE generates hypothetical documents using InstructGPT and Contriever.",
                        "4. Experiments\nHyDE reports 61.3 nDCG@10 on TREC DL19.",
                    ],
                ),
            ),
        ]
    )
    _, col = _ephemeral_collection(name)
    ef = DeterministicHashEmbeddings()
    index_extracted_documents(docs, collection=col, embedding_function=ef)
    return col, ef


class TestThreeAgentPipeline:
    """Test 3 — Three-Agent LangGraph Pipeline."""

    def test_full_sequential_approved_flow(self):
        col, ef = _seed_sample_collection("test_pipeline_approved")

        def mock_llm(system_prompt: str, user_prompt: str) -> Dict[str, Any]:
            if system_prompt.startswith("You are the Retrieval Agent"):
                return {"sub_queries": ["retrieval mechanism", "benchmark scores"]}
            if system_prompt.startswith("You are the Analysis Agent"):
                return {
                    "published_findings": [
                        {
                            "claim": "RAG-Sequence achieves 44.5 Exact Match on Natural Questions.",
                            "paper_title": "RAG Paper",
                            "doc_id": "rag.pdf",
                            "page": 2,
                            "section": "4. Experiments",
                            "citation": "[RAG Paper, Page 2, Section 4. Experiments]",
                        },
                        {
                            "claim": "HyDE reports 61.3 nDCG@10 on TREC DL19.",
                            "paper_title": "HyDE Paper",
                            "doc_id": "hyde.pdf",
                            "page": 2,
                            "section": "4. Experiments",
                            "citation": "[HyDE Paper, Page 2, Section 4. Experiments]",
                        },
                    ],
                    "analytical_interpretation": "RAG uses supervised fine-tuning with DPR while HyDE is zero-shot.",
                    "incomparable_results": [
                        {
                            "papers_involved": "RAG Paper vs HyDE Paper",
                            "differing_dimensions": "Datasets and Metrics (Natural Questions EM vs TREC DL19 nDCG@10)",
                            "reason": "Different tasks and metrics cannot be numerically ranked.",
                            "limitation": "Do not treat 61.3 nDCG@10 as superior to 44.5 EM.",
                        }
                    ],
                    "comparison_matrix": [
                        {
                            "Method": "RAG-Sequence",
                            "Dataset/Benchmark": "Natural Questions",
                            "Key Metric": "Exact Match",
                            "Reported Score": "44.5",
                            "Citation": "[RAG Paper, Page 2, Section 4. Experiments]",
                        }
                    ],
                    "unreported_aspects": [],
                }
            return {
                "status": "approved",
                "verified_claims_count": 2,
                "unsupported_claims": [],
                "contradictions_found": [],
                "missing_evidence": [],
                "reviewer_feedback": "All claims verified.",
                "escalation_reason": "",
            }

        state = run_comparison_pipeline(
            user_query="Compare retrieval mechanisms and QA results across papers.",
            collection=col,
            embedding_function=ef,
            llm_fn=mock_llm,
        )

        assert state["verification_report"]["status"] == "approved"
        assert state["needs_human_review"] is False
        assert state["revision_count"] == 0
        assert len(state["retrieved_evidence"]) >= 2
        agents_order = [step["agent"] for step in state["agent_trace"]]
        assert agents_order == ["Retrieval Agent", "Analysis Agent", "Verification Agent"]


class TestSelfCorrectionAndEscalation:
    """Tests 4, 5, and 6 — Self-Correction, Missing Evidence, and Contradictions."""

    def test_self_correction_loop_fixes_unsupported_claim(self):
        col, ef = _seed_sample_collection("test_self_correction")
        analysis_calls = {"count": 0}
        seen_feedbacks: List[str] = []

        def mock_llm(system_prompt: str, user_prompt: str) -> Dict[str, Any]:
            if system_prompt.startswith("You are the Retrieval Agent"):
                return {"sub_queries": ["RAG Natural Questions score", "HyDE TREC DL19"]}
            if system_prompt.startswith("You are the Analysis Agent"):
                analysis_calls["count"] += 1
                if "REVISION REQUIRED" in user_prompt:
                    seen_feedbacks.append(user_prompt)
                    return {
                        "published_findings": [
                            {
                                "claim": "RAG-Sequence achieves 44.5 Exact Match on Natural Questions.",
                                "paper_title": "RAG Paper",
                                "doc_id": "rag.pdf",
                                "page": 2,
                                "section": "4. Experiments",
                                "citation": "[RAG Paper, Page 2, Section 4. Experiments]",
                            }
                        ],
                        "analytical_interpretation": "Corrected synthesis grounded in retrieved pages.",
                        "incomparable_results": [],
                        "comparison_matrix": [
                            {
                                "Method": "RAG-Sequence",
                                "Dataset/Benchmark": "Natural Questions",
                                "Key Metric": "Exact Match",
                                "Reported Score": "44.5",
                                "Citation": "[RAG Paper, Page 2, Section 4. Experiments]",
                            }
                        ],
                        "unreported_aspects": [],
                    }
                # First pass intentionally cites non-existent page 99
                return {
                    "published_findings": [
                        {
                            "claim": "RAG achieves 99.9 Exact Match on Natural Questions.",
                            "paper_title": "RAG Paper",
                            "doc_id": "rag.pdf",
                            "page": 99,
                            "section": "4. Experiments",
                            "citation": "[RAG Paper, Page 99, Section 4. Experiments]",
                        }
                    ],
                    "analytical_interpretation": "Initial draft with unverified score.",
                    "incomparable_results": [],
                    "comparison_matrix": [],
                    "unreported_aspects": [],
                }
            # Verification Agent
            if "Page 99" in user_prompt or "99.9" in user_prompt:
                return {
                    "status": "needs_revision",
                    "verified_claims_count": 0,
                    "unsupported_claims": ["Score 99.9 on Page 99 is not in retrieved evidence."],
                    "contradictions_found": [],
                    "missing_evidence": [],
                    "reviewer_feedback": "Remove unverified 99.9 score on Page 99 and cite Page 2 (44.5 EM).",
                    "escalation_reason": "",
                }
            return {
                "status": "approved",
                "verified_claims_count": 1,
                "unsupported_claims": [],
                "contradictions_found": [],
                "missing_evidence": [],
                "reviewer_feedback": "Revised analysis verified.",
                "escalation_reason": "",
            }

        state = run_comparison_pipeline(
            user_query="Compare Natural Questions results.",
            collection=col,
            embedding_function=ef,
            llm_fn=mock_llm,
        )

        assert analysis_calls["count"] == 2
        assert len(seen_feedbacks) == 1
        assert "Page 99" in seen_feedbacks[0]
        assert state["revision_count"] == 1
        assert state["verification_report"]["status"] == "approved"
        assert state["needs_human_review"] is False
        assert [s["agent"] for s in state["agent_trace"]] == [
            "Retrieval Agent",
            "Analysis Agent",
            "Verification Agent",
            "Analysis Agent",
            "Verification Agent",
        ]

    def test_retry_limit_enforced_and_escalates(self):
        col, ef = _seed_sample_collection("test_retry_limit")

        def mock_llm(system_prompt: str, user_prompt: str) -> Dict[str, Any]:
            if system_prompt.startswith("You are the Retrieval Agent"):
                return {"sub_queries": ["RAG score", "HyDE score"]}
            if system_prompt.startswith("You are the Analysis Agent"):
                return {
                    "published_findings": [
                        {
                            "claim": "Fabricated claim on page 77.",
                            "paper_title": "RAG Paper",
                            "doc_id": "rag.pdf",
                            "page": 77,
                            "section": "Results",
                            "citation": "[RAG Paper, Page 77, Section Results]",
                        }
                    ],
                    "analytical_interpretation": "Stubborn ungrounded claim.",
                    "incomparable_results": [],
                    "comparison_matrix": [],
                    "unreported_aspects": [],
                }
            return {
                "status": "needs_revision",
                "verified_claims_count": 0,
                "unsupported_claims": ["Page 77 does not exist."],
                "contradictions_found": [],
                "missing_evidence": [],
                "reviewer_feedback": "Page 77 is invalid.",
                "escalation_reason": "",
            }

        state = run_comparison_pipeline(
            user_query="Compare RAG scores.",
            collection=col,
            embedding_function=ef,
            llm_fn=mock_llm,
        )

        assert state["revision_count"] == 2
        assert state["verification_report"]["status"] == "escalate_human_review"
        assert state["needs_human_review"] is True
        assert "2" in state["escalation_message"]

    def test_missing_evidence_escalation(self):
        col, ef = _seed_sample_collection("test_missing_evidence")

        def mock_llm(system_prompt: str, user_prompt: str) -> Dict[str, Any]:
            if system_prompt.startswith("You are the Retrieval Agent"):
                return {"sub_queries": ["NVIDIA H100 latency ms", "training CO2 emissions"]}
            if system_prompt.startswith("You are the Analysis Agent"):
                return {
                    "published_findings": [],
                    "analytical_interpretation": "Neither paper reports H100 latency or CO2 emissions.",
                    "incomparable_results": [],
                    "comparison_matrix": [],
                    "unreported_aspects": [
                        "NVIDIA H100 inference latency in milliseconds",
                        "Training CO2 emissions",
                    ],
                }
            return {
                "status": "escalate_human_review",
                "verified_claims_count": 0,
                "unsupported_claims": [],
                "contradictions_found": [],
                "missing_evidence": [
                    "NVIDIA H100 inference latency in ms is not reported in any uploaded paper.",
                    "Training CO2 emissions are not reported in any uploaded paper.",
                ],
                "reviewer_feedback": "Requested hardware latency and emissions metrics are absent.",
                "escalation_reason": "Cannot compare unreported hardware latency or CO2 metrics.",
            }

        state = run_comparison_pipeline(
            user_query="Compare exact inference latency in ms on NVIDIA H100 GPUs and training CO2 emissions.",
            collection=col,
            embedding_function=ef,
            llm_fn=mock_llm,
        )

        assert state["needs_human_review"] is True
        assert state["verification_report"]["status"] == "escalate_human_review"
        assert len(state["verification_report"]["missing_evidence"]) == 2
        assert "Missing evidence" in state["escalation_message"]
        assert state["draft_analysis"]["comparison_matrix"] == []

    def test_contradictory_evidence_escalation(self):
        col, ef = _seed_sample_collection("test_contradictions")

        def mock_llm(system_prompt: str, user_prompt: str) -> Dict[str, Any]:
            if system_prompt.startswith("You are the Retrieval Agent"):
                return {"sub_queries": ["Natural Questions EM", "contradicting scores"]}
            if system_prompt.startswith("You are the Analysis Agent"):
                return {
                    "published_findings": [
                        {
                            "claim": "RAG reports 44.5 EM on Natural Questions.",
                            "paper_title": "RAG Paper",
                            "doc_id": "rag.pdf",
                            "page": 2,
                            "section": "4. Experiments",
                            "citation": "[RAG Paper, Page 2, Section 4. Experiments]",
                        }
                    ],
                    "analytical_interpretation": "Two papers report conflicting values under the same protocol.",
                    "incomparable_results": [],
                    "comparison_matrix": [],
                    "unreported_aspects": [],
                }
            return {
                "status": "escalate_human_review",
                "verified_claims_count": 1,
                "unsupported_claims": [],
                "contradictions_found": [
                    "Paper A reports 44.5 EM while Paper B replication claims 31.2 EM on the identical split."
                ],
                "missing_evidence": [],
                "reviewer_feedback": "Irreconcilable empirical contradiction requires human verification.",
                "escalation_reason": "Conflicting benchmark values across identical evaluation splits.",
            }

        state = run_comparison_pipeline(
            user_query="Compare Natural Questions Exact Match.",
            collection=col,
            embedding_function=ef,
            llm_fn=mock_llm,
        )

        assert state["needs_human_review"] is True
        assert state["verification_report"]["status"] == "escalate_human_review"
        assert len(state["verification_report"]["contradictions_found"]) == 1
        assert "contradictions" in state["escalation_message"].lower()


class TestSamplePapersOnDisk:
    """Validate the 3 real sample PDFs in sample_papers/."""

    def test_sample_pdfs_exist_and_extract_cleanly(self):
        paths = [
            "sample_papers/lewis2020_rag.pdf",
            "sample_papers/gao2022_hyde.pdf",
            "sample_papers/asai2023_selfrag.pdf",
        ]
        for p in paths:
            assert os.path.exists(p), f"Missing sample paper: {p}"
        docs = extract_multiple_pdfs(paths)
        assert len(docs) == 3
        assert docs[0].page_count == 19
        assert docs[1].page_count == 11
        assert docs[2].page_count == 30
        for d in docs:
            chunks = chunk_extracted_document(d)
            assert len(chunks) > 20
            assert d.paper_title


class TestPerformanceAndReliabilityOverhaul:
    """Verify batch embeddings, duplicate skipping, error diagnostics, and pipeline hardening."""

    def test_batch_embeddings_50_per_call_and_progress_callback(self):
        from types import SimpleNamespace
        from researchmate.rag import GeminiRetrievalEmbeddings

        emb = GeminiRetrievalEmbeddings(
            model="models/gemini-embedding-001",
            google_api_key="AIzaSyDummyTestKey123456",
            batch_size=50,
        )
        calls: List[int] = []

        def fake_embed_content(model, contents, config=None):
            calls.append(len(contents))
            return SimpleNamespace(
                embeddings=[SimpleNamespace(values=[0.1, 0.2, 0.3]) for _ in contents]
            )

        emb._client.models.embed_content = fake_embed_content
        progress_events: List[tuple] = []

        vectors = emb.embed_documents(
            [f"chunk {i}" for i in range(120)],
            progress_callback=lambda b, tb, done, tot: progress_events.append((b, tb, done, tot)),
        )
        assert len(vectors) == 120
        assert calls == [50, 50, 20]
        assert progress_events == [(1, 3, 50, 120), (2, 3, 100, 120), (3, 3, 120, 120)]

    def test_duplicate_skipping_returns_already_indexed(self):
        docs = extract_multiple_pdfs(
            [("dup.pdf", _make_pdf_bytes("Duplicate Skip Paper", ["Abstract\nContent page 1.", "2. Methods\nContent page 2."]))]
        )
        _, col = _ephemeral_collection("test_duplicate_skip")
        ef = DeterministicHashEmbeddings()

        first = index_extracted_documents(docs, collection=col, embedding_function=ef)
        assert first["papers"][0]["status"] == "indexed"
        assert first["total_chunks_added"] > 0

        # Replace embed_documents with a sentinel that would fail if called again
        class FailIfCalledEF(DeterministicHashEmbeddings):
            def embed_documents(self, texts: List[str]) -> List[List[float]]:
                raise AssertionError("embed_documents should not be called for already indexed files")

        second = index_extracted_documents(docs, collection=col, embedding_function=FailIfCalledEF())
        assert second["papers"][0]["status"] == "Already indexed"
        assert second["skipped_papers"] == 1
        assert second["total_chunks_added"] == 0

    def test_fail_fast_error_diagnostics_surface_http_model_and_raw_error(self):
        from researchmate.rag import EmbeddingError, GenerationError, GeminiRetrievalEmbeddings

        emb = GeminiRetrievalEmbeddings(
            model="models/gemini-embedding-001",
            google_api_key="AIzaSySecretKeyToMask999",
        )

        def fail_429(model, contents, config=None):
            raise RuntimeError("429 RESOURCE_EXHAUSTED for AIzaSySecretKeyToMask999: free tier limit reached")

        emb._client.models.embed_content = fail_429
        with pytest.raises(EmbeddingError) as exc_info:
            emb.embed_documents(["hello world"])
        msg = str(exc_info.value)
        assert "HTTP 429" in msg
        assert "models/gemini-embedding-001" in msg
        assert "free tier limit reached" in msg
        assert "AIzaSySecretKeyToMask999" not in msg
        assert "[REDACTED_API_KEY]" in msg

        # Also verify GenerationError propagates cleanly through LangGraph instead of being swallowed
        col, ef = _seed_sample_collection("test_generation_error_prop")

        def failing_llm(system_prompt: str, user_prompt: str):
            if system_prompt.startswith("You are the Retrieval Agent"):
                return {"sub_queries": ["RAG benchmark", "HyDE benchmark"]}
            raise GenerationError("HTTP 403 on model 'gemini-3.5-flash-lite' — Fix: Auth rejected | Raw error: permission denied")

        with pytest.raises(GenerationError) as gen_exc:
            run_comparison_pipeline(
                user_query="Compare benchmarks.",
                collection=col,
                embedding_function=ef,
                llm_fn=failing_llm,
            )
        assert "HTTP 403" in str(gen_exc.value)
        assert "gemini-3.5-flash-lite" in str(gen_exc.value)

    def test_defensive_json_recovery_and_12_chunk_cap(self):
        # 5 papers with 3+ chunks each -> cap at 12 chunks total
        docs = extract_multiple_pdfs(
            [
                (f"paper_{i}.pdf", _make_pdf_bytes(f"Paper {i}", [f"Abstract\nRetrieval benchmark method {i}.", f"4. Experiments\nDataset score {i}."]))
                for i in range(1, 6)
            ]
        )
        _, col = _ephemeral_collection("test_12_chunk_cap")
        ef = DeterministicHashEmbeddings()
        index_extracted_documents(docs, collection=col, embedding_function=ef, chunk_size=40, chunk_overlap=5)

        def malformed_analysis_llm(system_prompt: str, user_prompt: str):
            if system_prompt.startswith("You are the Retrieval Agent"):
                return "Here is JSON:\n```json\n{\"sub_queries\": [\"retrieval method\", \"dataset score\"]}\n```"
            if system_prompt.startswith("You are the Analysis Agent"):
                # Completely unparseable prose to test defensive recovery
                return "Sorry, I forgot to format this as JSON!"
            return {
                "status": "escalate_human_review",
                "verified_claims_count": 0,
                "unsupported_claims": [],
                "contradictions_found": [],
                "missing_evidence": ["Analysis returned non-JSON prose."],
                "reviewer_feedback": "Needs human review due to malformed draft.",
                "escalation_reason": "Defensive recovery triggered.",
            }

        state = run_comparison_pipeline(
            user_query="Compare retrieval methods.",
            collection=col,
            embedding_function=ef,
            llm_fn=malformed_analysis_llm,
            top_k_per_paper=3,
            max_total_chunks=12,
        )
        assert len(state["retrieved_evidence"]) <= 12
        assert state["needs_human_review"] is True
        assert "recovered safely" in state["draft_analysis"]["analytical_interpretation"]

    def test_rate_limit_429_retries_with_server_delay(self, monkeypatch):
        from types import SimpleNamespace
        from researchmate import rag as rag_mod

        slept: List[float] = []
        monkeypatch.setattr(rag_mod.time, "sleep", lambda s: slept.append(s))

        emb = rag_mod.GeminiRetrievalEmbeddings(
            model="models/gemini-embedding-001",
            google_api_key="AIzaSyDummyTestKey123456",
        )
        attempts = {"count": 0}

        def flaky_429_then_ok(model, contents, config=None):
            attempts["count"] += 1
            if attempts["count"] == 1:
                raise RuntimeError("429 RESOURCE_EXHAUSTED. Please retry in 12.5s.")
            return SimpleNamespace(
                embeddings=[SimpleNamespace(values=[0.1, 0.2, 0.3]) for _ in contents]
            )

        emb._client.models.embed_content = flaky_429_then_ok
        vectors = emb.embed_documents(["hello world"])
        assert len(vectors) == 1
        assert attempts["count"] == 2
        assert slept == [14.0]

    def test_local_onnx_embeddings_without_api_key(self):
        from researchmate.rag import LocalOnnxEmbeddings, get_embedding_function

        ef = get_embedding_function(provider="local")
        assert isinstance(ef, LocalOnnxEmbeddings)
        doc_vecs = ef.embed_documents(["retrieval augmented generation", "dense retrieval"])
        q_vec = ef.embed_query("rag")
        assert len(doc_vecs) == 2
        assert len(doc_vecs[0]) == 384
        assert len(q_vec) == 384
