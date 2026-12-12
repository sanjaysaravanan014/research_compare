"""Agent 2 — Analysis Agent (Cross-Paper Research Analysis Specialist)."""

from __future__ import annotations

import json
from typing import Any, Callable, Dict, List, Optional

from researchmate.agents.state import (
    ComparisonMatrixRowModel,
    ComparisonState,
    DraftAnalysisModel,
    IncomparableResultModel,
    PublishedFindingModel,
)
from researchmate.prompts import ANALYSIS_SYSTEM_PROMPT, call_gemini_json, parse_json_response
from researchmate.rag import RAGError, format_evidence_for_prompt, format_short_citation


def _normalize_draft_analysis(raw_data: Any, retrieved_evidence: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Validate and normalize raw LLM analysis JSON into the ComparisonState draft_analysis structure."""
    if not isinstance(raw_data, dict):
        raw_data = {}

    evidence_by_doc = {str(e.get("doc_id", "")): e for e in retrieved_evidence}
    evidence_by_title = {str(e.get("paper_title", "")).lower(): e for e in retrieved_evidence}

    normalized_findings: List[Dict[str, Any]] = []
    for item in raw_data.get("published_findings") or []:
        if not isinstance(item, dict):
            continue
        claim = str(item.get("claim") or "").strip()
        if not claim:
            continue
        doc_id = str(item.get("doc_id") or "").strip()
        paper_title = str(item.get("paper_title") or "").strip()
        page = item.get("page") or 1
        try:
            page_int = max(1, int(page))
        except (TypeError, ValueError):
            page_int = 1
        section = str(item.get("section") or "General").strip()

        if not paper_title and doc_id in evidence_by_doc:
            paper_title = str(evidence_by_doc[doc_id].get("paper_title") or doc_id)
        if not doc_id and paper_title.lower() in evidence_by_title:
            doc_id = str(evidence_by_title[paper_title.lower()].get("doc_id") or "")

        citation = str(item.get("citation") or "").strip()
        if not citation or "[" not in citation:
            citation = format_short_citation(paper_title or doc_id or "Unknown Paper", page_int, section)

        model_item = PublishedFindingModel(
            claim=claim,
            paper_title=paper_title or doc_id,
            doc_id=doc_id,
            page=page_int,
            section=section,
            citation=citation,
        )
        normalized_findings.append(model_item.model_dump())

    normalized_incomparable: List[Dict[str, Any]] = []
    for item in raw_data.get("incomparable_results") or []:
        if not isinstance(item, dict):
            continue
        model_inc = IncomparableResultModel(
            papers_involved=str(item.get("papers_involved") or "Multiple Papers").strip(),
            differing_dimensions=str(item.get("differing_dimensions") or "Metrics / Datasets / Setup").strip(),
            reason=str(item.get("reason") or "").strip(),
            limitation=str(item.get("limitation") or "").strip(),
        )
        if model_inc.reason or model_inc.limitation:
            normalized_incomparable.append(model_inc.model_dump())

    normalized_matrix: List[Dict[str, str]] = []
    for row in raw_data.get("comparison_matrix") or []:
        if not isinstance(row, dict):
            continue
        model_row = ComparisonMatrixRowModel(
            Method=str(row.get("Method") or row.get("method") or "").strip(),
            **{
                "Dataset/Benchmark": str(
                    row.get("Dataset/Benchmark") or row.get("dataset") or row.get("dataset_benchmark") or ""
                ).strip(),
                "Key Metric": str(row.get("Key Metric") or row.get("metric") or row.get("key_metric") or "").strip(),
                "Reported Score": str(
                    row.get("Reported Score") or row.get("score") or row.get("reported_score") or ""
                ).strip(),
                "Citation": str(row.get("Citation") or row.get("citation") or "").strip(),
            },
        )
        row_dict = model_row.to_row_dict()
        if any(row_dict.values()):
            normalized_matrix.append(row_dict)

    unreported = [
        str(u).strip()
        for u in (raw_data.get("unreported_aspects") or [])
        if str(u).strip()
    ]

    analytical_interpretation = str(raw_data.get("analytical_interpretation") or "").strip()

    validated = DraftAnalysisModel(
        published_findings=[PublishedFindingModel(**f) for f in normalized_findings],
        analytical_interpretation=analytical_interpretation,
        incomparable_results=[IncomparableResultModel(**i) for i in normalized_incomparable],
        comparison_matrix=normalized_matrix,
        unreported_aspects=unreported,
    )
    return validated.model_dump()


def make_analysis_node(
    llm_fn: Optional[Callable[[str, str], Any]] = None,
):
    """Create the LangGraph node function for Agent 2 (Analysis Agent)."""

    def analysis_agent_node(state: ComparisonState) -> Dict[str, Any]:
        user_query = (state.get("user_query") or "").strip()
        indexed_papers = list(state.get("indexed_papers") or [])
        retrieved_evidence = list(state.get("retrieved_evidence") or [])
        revision_count = int(state.get("revision_count") or 0)
        verification_report = dict(state.get("verification_report") or {})
        trace = list(state.get("agent_trace") or [])

        if not retrieved_evidence:
            empty_draft = {
                "published_findings": [],
                "analytical_interpretation": (
                    "No supporting passages were retrieved from ChromaDB for the current query. "
                    "Please upload and index research PDFs before running a comparison."
                ),
                "incomparable_results": [],
                "comparison_matrix": [],
                "unreported_aspects": [user_query] if user_query else [],
            }
            trace.append(
                {
                    "step": len(trace) + 1,
                    "agent": "Analysis Agent",
                    "role": "Cross-Paper Research Analysis Specialist",
                    "inputs": {"evidence_count": 0, "revision_count": revision_count},
                    "work_performed": "Skipped synthesis because zero evidence passages were retrieved.",
                    "outputs": {"published_findings": 0, "comparison_matrix_rows": 0},
                    "verification_result": "N/A",
                    "routing_decision": "Proceed to Verification Agent",
                }
            )
            return {"draft_analysis": empty_draft, "agent_trace": trace}

        papers_header = "\n".join(
            f"- Paper Title: {p.get('paper_title', p.get('doc_id'))} | File: {p.get('doc_id')} | Pages: {p.get('page_count', 0)}"
            for p in indexed_papers
        )
        evidence_block = format_evidence_for_prompt(retrieved_evidence)

        revision_block = ""
        if revision_count > 0:
            revision_block = (
                "\n\n=== REVISION REQUIRED (ATTEMPT #"
                f"{revision_count}) ===\n"
                f"Verification Agent Feedback: {verification_report.get('reviewer_feedback', '')}\n"
                f"Flagged Unsupported Claims: {json.dumps(verification_report.get('unsupported_claims', []))}\n"
                f"Missing Evidence Notes: {json.dumps(verification_report.get('missing_evidence', []))}\n"
                "You MUST remove or correct every unsupported claim, verify every citation against the "
                "retrieved evidence below, and never repeat ungrounded numbers.\n"
            )

        user_prompt = (
            f"User Comparison Query:\n{user_query}\n\n"
            f"Indexed Papers ({len(indexed_papers)}):\n{papers_header}\n"
            f"{revision_block}\n"
            f"Retrieved Evidence Passages ({len(retrieved_evidence)}):\n{evidence_block}\n\n"
            "Produce the strictly grounded JSON comparison output separating published_findings, "
            "analytical_interpretation, incomparable_results, comparison_matrix, and unreported_aspects."
        )

        caller = llm_fn or call_gemini_json
        try:
            raw_response = caller(ANALYSIS_SYSTEM_PROMPT, user_prompt)
            if isinstance(raw_response, str):
                raw_response = parse_json_response(raw_response)
        except RAGError:
            raise
        except Exception as parse_exc:
            raw_response = {
                "published_findings": [],
                "analytical_interpretation": (
                    "Analysis Agent received non-JSON model output and recovered safely. "
                    f"Parser detail: {parse_exc}"
                ),
                "incomparable_results": [],
                "comparison_matrix": [],
                "unreported_aspects": [user_query] if user_query else [],
            }
        draft_analysis = _normalize_draft_analysis(raw_response, retrieved_evidence)

        mode_label = (
            f"Revision #{revision_count} addressing Verification Agent feedback"
            if revision_count > 0
            else "Initial cross-paper synthesis"
        )
        trace.append(
            {
                "step": len(trace) + 1,
                "agent": "Analysis Agent",
                "role": "Cross-Paper Research Analysis Specialist",
                "inputs": {
                    "evidence_count": len(retrieved_evidence),
                    "revision_count": revision_count,
                    "reviewer_feedback": verification_report.get("reviewer_feedback", "") if revision_count > 0 else "",
                },
                "work_performed": (
                    f"Executed {mode_label}; generated {len(draft_analysis['published_findings'])} "
                    f"cited findings, {len(draft_analysis['incomparable_results'])} incomparability warnings, "
                    f"and {len(draft_analysis['comparison_matrix'])} matrix rows."
                ),
                "outputs": {
                    "published_findings_count": len(draft_analysis["published_findings"]),
                    "incomparable_results_count": len(draft_analysis["incomparable_results"]),
                    "comparison_matrix_rows": len(draft_analysis["comparison_matrix"]),
                    "unreported_aspects": draft_analysis["unreported_aspects"],
                },
                "verification_result": "Pending Verification Agent audit",
                "routing_decision": "Proceed to Verification Agent",
            }
        )

        return {
            "draft_analysis": draft_analysis,
            "agent_trace": trace,
        }

    return analysis_agent_node
