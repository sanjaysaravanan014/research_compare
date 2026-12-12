"""Reproducible live Gemini demonstration runner for PaperCompare AI.

Runs both required demonstrations against the 3 sample papers in sample_papers/
using live Google Gemini embeddings (models/gemini-embedding-001), ChromaDB
persistence (./chroma_db), and the three-agent LangGraph pipeline:
1. Cross-paper comparison of RAG, HyDE, and Self-RAG
2. Missing-evidence escalation (NVIDIA H100 latency & training CO2 emissions)
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List

from researchmate.agents.graph import run_comparison_pipeline
from researchmate.config import settings
from researchmate.pdf import extract_multiple_pdfs
from researchmate.rag import (
    GeminiRetrievalEmbeddings,
    MissingAPIKeyError,
    get_collection,
    get_collection_inventory,
    index_extracted_documents,
)

SAMPLE_PATHS = [
    os.path.join("sample_papers", "lewis2020_rag.pdf"),
    os.path.join("sample_papers", "gao2022_hyde.pdf"),
    os.path.join("sample_papers", "asai2023_selfrag.pdf"),
]

QUERY_1 = (
    "Compare the retrieval mechanisms, training strategies, datasets, and reported QA benchmark "
    "results across all indexed papers."
)
QUERY_2 = (
    "Compare the exact inference latency in milliseconds on NVIDIA H100 GPUs and training CO2 "
    "emissions reported across these papers."
)


def _format_demo_report(title: str, mode: str, inventory: List[Dict[str, Any]], state: Dict[str, Any]) -> str:
    lines = [
        "=" * 80,
        f"PAPERCOMPARE AI — {title}",
        f"Execution Mode: {mode}",
        "=" * 80,
        "",
        "INDEXED PAPERS:",
    ]
    for p in inventory:
        lines.append(
            f"  - {p['paper_title']} | File: {p['doc_id']} | Pages: {p['page_count']} | Chunks: {p['chunk_count']}"
        )

    lines.extend(
        [
            "",
            f"USER QUERY: {state.get('user_query', '')}",
            f"SUB-QUERIES: {json.dumps(state.get('sub_queries', []), indent=2)}",
            f"RETRIEVED CHUNKS COUNT: {len(state.get('retrieved_evidence', []))}",
            "",
            "EVIDENCE COVERAGE:",
            json.dumps(state.get("evidence_coverage", {}), indent=2),
            "",
            "-" * 80,
            "MULTI-AGENT COLLABORATION TRACE:",
            "-" * 80,
        ]
    )
    for step in state.get("agent_trace", []):
        lines.append(
            f"[Step {step.get('step')}] {step.get('agent')} ({step.get('role')})\n"
            f"  Work: {step.get('work_performed')}\n"
            f"  Verification: {step.get('verification_result')} | Routing: {step.get('routing_decision')}"
        )

    draft = state.get("draft_analysis", {})
    lines.extend(
        [
            "",
            "-" * 80,
            "SECTION 1 — PUBLISHED FINDINGS:",
            "-" * 80,
        ]
    )
    findings = draft.get("published_findings", [])
    if findings:
        for idx, f in enumerate(findings, start=1):
            lines.append(f"{idx}. {f.get('claim')}\n   Citation: {f.get('citation')}")
    else:
        lines.append("  (None — no directly supported findings for the requested metrics.)")

    lines.extend(
        [
            "",
            "-" * 80,
            "SECTION 2 — ANALYTICAL INTERPRETATION:",
            "-" * 80,
            draft.get("analytical_interpretation", ""),
            "",
            "-" * 80,
            "SECTION 3 — INCOMPARABLE RESULTS:",
            "-" * 80,
            json.dumps(draft.get("incomparable_results", []), indent=2),
            "",
            "-" * 80,
            "SECTION 4 — COMPARISON MATRIX:",
            "-" * 80,
            json.dumps(draft.get("comparison_matrix", []), indent=2),
            "",
            "-" * 80,
            "VERIFICATION REPORT & ESCALATION STATE:",
            "-" * 80,
            json.dumps(state.get("verification_report", {}), indent=2),
            f"revision_count: {state.get('revision_count')}",
            f"needs_human_review: {state.get('needs_human_review')}",
            f"escalation_message: {state.get('escalation_message')}",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    key = (settings.gemini_api_key or "").strip()
    if not key or key in ("your_api_key_here", "your_gemini_api_key_here"):
        raise MissingAPIKeyError(
            "GEMINI_API_KEY is not configured in .env or environment variables."
        )

    os.makedirs("demo_outputs", exist_ok=True)
    docs = extract_multiple_pdfs(SAMPLE_PATHS)
    collection = get_collection()
    ef = GeminiRetrievalEmbeddings(batch_size=45)

    def _log_progress(stage: str, msg: str, elapsed: float) -> None:
        print(f"[{elapsed:5.1f}s] {stage}: {msg}", flush=True)

    index_extracted_documents(
        docs,
        collection=collection,
        embedding_function=ef,
        on_progress=_log_progress,
    )
    inventory = get_collection_inventory(collection=collection)["indexed_papers"]
    mode_label = f"LIVE GEMINI API ({settings.gemini_model} + {settings.gemini_embedding_model})"

    print("Running Demonstration 1 (Cross-Paper Comparison)...", flush=True)
    state_1 = run_comparison_pipeline(
        user_query=QUERY_1,
        indexed_papers=inventory,
        collection=collection,
        embedding_function=ef,
        top_k_per_paper=4,
    )
    out_1 = _format_demo_report("DEMONSTRATION 1: CROSS-PAPER COMPARISON", mode_label, inventory, state_1)
    with open("demo_outputs/cross_paper_comparison.txt", "w", encoding="utf-8") as fh:
        fh.write(out_1)

    print("Running Demonstration 2 (Missing-Evidence Escalation)...", flush=True)
    state_2 = run_comparison_pipeline(
        user_query=QUERY_2,
        indexed_papers=inventory,
        collection=collection,
        embedding_function=ef,
        top_k_per_paper=4,
    )
    out_2 = _format_demo_report("DEMONSTRATION 2: MISSING-EVIDENCE ESCALATION", mode_label, inventory, state_2)
    with open("demo_outputs/missing_evidence_escalation.txt", "w", encoding="utf-8") as fh:
        fh.write(out_2)

    print("Saved demo_outputs/cross_paper_comparison.txt")
    print("Saved demo_outputs/missing_evidence_escalation.txt")
    print("Demo 1 status:", state_1["verification_report"]["status"], "| chunks:", len(state_1["retrieved_evidence"]))
    print("Demo 2 status:", state_2["verification_report"]["status"], "| needs_human_review:", state_2["needs_human_review"])


if __name__ == "__main__":
    main()
