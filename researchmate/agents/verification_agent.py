"""Agent 3 — Verification Agent (Independent Research Evidence Auditor)."""

from __future__ import annotations

import json
import re
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from researchmate.agents.state import ComparisonState, VerificationReportModel
from researchmate.prompts import VERIFICATION_SYSTEM_PROMPT, call_gemini_json, parse_json_response
from researchmate.rag import RAGError, format_evidence_for_prompt


MAX_REVISIONS = 2


def _extract_page_from_citation(citation: str) -> Optional[int]:
    m = re.search(r"Page\s+(\d+)", citation or "", re.IGNORECASE)
    return int(m.group(1)) if m else None


def _run_deterministic_citation_audit(
    draft_analysis: Dict[str, Any],
    retrieved_evidence: List[Dict[str, Any]],
) -> List[str]:
    """Verify programmatically that cited papers and pages exist in retrieved_evidence."""
    if not retrieved_evidence:
        return []

    valid_doc_pages: Set[Tuple[str, int]] = set()
    valid_title_pages: Set[Tuple[str, int]] = set()
    valid_pages_any: Set[int] = set()

    for ev in retrieved_evidence:
        doc_id = str(ev.get("doc_id") or "").strip().lower()
        title = str(ev.get("paper_title") or "").strip().lower()
        page = int(ev.get("page") or 1)
        if doc_id:
            valid_doc_pages.add((doc_id, page))
        if title:
            valid_title_pages.add((title, page))
        valid_pages_any.add(page)

    issues: List[str] = []

    for idx, finding in enumerate(draft_analysis.get("published_findings") or [], start=1):
        claim = str(finding.get("claim") or "").strip()
        doc_id = str(finding.get("doc_id") or "").strip().lower()
        title = str(finding.get("paper_title") or "").strip().lower()
        page = int(finding.get("page") or _extract_page_from_citation(str(finding.get("citation") or "")) or 0)
        citation = str(finding.get("citation") or "").strip()

        if not citation:
            issues.append(f"Finding #{idx} ('{claim[:80]}...') is missing an explicit citation.")
            continue

        matched = False
        if doc_id and (doc_id, page) in valid_doc_pages:
            matched = True
        elif title and any(
            (title in vt or vt in title) and vp == page
            for vt, vp in valid_title_pages
        ):
            matched = True
        elif page in valid_pages_any and any(
            (vt in citation.lower() or did in citation.lower())
            for (vt, vp), (did, dp) in zip(valid_title_pages, valid_doc_pages)
            if vp == page or dp == page
        ):
            matched = True

        if not matched:
            issues.append(
                f"Finding #{idx} cites '{citation}' (page {page}), which does not match any retrieved evidence chunk."
            )

    for idx, row in enumerate(draft_analysis.get("comparison_matrix") or [], start=1):
        cit = str(row.get("Citation") or "").strip()
        if not cit:
            issues.append(f"Comparison matrix row #{idx} ('{row.get('Method', '')}') is missing a citation.")
            continue
        cit_page = _extract_page_from_citation(cit)
        if cit_page is not None and cit_page not in valid_pages_any:
            issues.append(
                f"Comparison matrix row #{idx} cites Page {cit_page}, which was not retrieved in evidence."
            )

    return issues


def _dedupe_strings(items: List[str]) -> List[str]:
    seen = set()
    out: List[str] = []
    for item in items:
        clean = str(item).strip()
        if clean and clean not in seen:
            seen.add(clean)
            out.append(clean)
    return out


def make_verification_node(
    llm_fn: Optional[Callable[[str, str], Any]] = None,
):
    """Create the LangGraph node function for Agent 3 (Verification Agent)."""

    def verification_agent_node(state: ComparisonState) -> Dict[str, Any]:
        user_query = (state.get("user_query") or "").strip()
        retrieved_evidence = list(state.get("retrieved_evidence") or [])
        draft_analysis = dict(state.get("draft_analysis") or {})
        current_revisions = int(state.get("revision_count") or 0)
        trace = list(state.get("agent_trace") or [])

        # Fast-path escalation when no evidence exists in ChromaDB
        if not retrieved_evidence:
            missing_msg = "No evidence passages were retrieved from any indexed paper for this query."
            report = VerificationReportModel(
                status="escalate_human_review",
                verified_claims_count=0,
                unsupported_claims=[],
                contradictions_found=[],
                missing_evidence=[missing_msg],
                reviewer_feedback="Cannot verify analysis without retrieved research evidence.",
                escalation_reason=missing_msg,
            ).model_dump()
            escalation_message = (
                "Human review is required because no supporting evidence was retrieved from the indexed papers. "
                "Please upload relevant research PDFs or verify your query."
            )
            trace.append(
                {
                    "step": len(trace) + 1,
                    "agent": "Verification Agent",
                    "role": "Independent Research Evidence Auditor",
                    "inputs": {"findings_count": 0, "revision_count": current_revisions},
                    "work_performed": "Checked retrieved evidence pool; zero passages available for verification.",
                    "outputs": report,
                    "verification_result": "escalate_human_review",
                    "routing_decision": "Escalate to Human Review (END)",
                }
            )
            return {
                "verification_report": report,
                "needs_human_review": True,
                "escalation_message": escalation_message,
                "agent_trace": trace,
            }

        det_unsupported = _run_deterministic_citation_audit(draft_analysis, retrieved_evidence)
        evidence_block = format_evidence_for_prompt(retrieved_evidence)

        user_prompt = (
            f"Original User Query:\n{user_query}\n\n"
            f"Current Revision Count: {current_revisions} (Max automatic revisions: {MAX_REVISIONS})\n\n"
            f"Draft Analysis to Audit:\n{json.dumps(draft_analysis, indent=2)}\n\n"
            f"Deterministic Citation Pre-Check Issues:\n{json.dumps(det_unsupported)}\n\n"
            f"Original Retrieved Evidence ({len(retrieved_evidence)} passages):\n{evidence_block}\n\n"
            "Audit every claim, number, dataset, metric, citation, comparability judgment, "
            "missing evidence, and empirical contradiction. Return the structured JSON verification report."
        )

        caller = llm_fn or call_gemini_json
        try:
            raw_audit = caller(VERIFICATION_SYSTEM_PROMPT, user_prompt)
            if isinstance(raw_audit, str):
                raw_audit = parse_json_response(raw_audit)
        except RAGError:
            raise
        except Exception as parse_exc:
            raw_audit = {
                "status": "escalate_human_review",
                "verified_claims_count": 0,
                "unsupported_claims": [],
                "contradictions_found": [],
                "missing_evidence": [f"Verification parser recovered from malformed output: {parse_exc}"],
                "reviewer_feedback": "Auditor output could not be parsed cleanly; escalated for human review.",
                "escalation_reason": "Malformed JSON returned by verification model.",
            }
        if not isinstance(raw_audit, dict):
            raw_audit = {}

        llm_status = str(raw_audit.get("status") or "approved").strip()
        if llm_status not in ("approved", "needs_revision", "escalate_human_review"):
            llm_status = "approved"

        unsupported = _dedupe_strings(
            list(raw_audit.get("unsupported_claims") or []) + det_unsupported
        )
        contradictions = _dedupe_strings(list(raw_audit.get("contradictions_found") or []))
        missing_ev = _dedupe_strings(list(raw_audit.get("missing_evidence") or []))
        feedback = str(raw_audit.get("reviewer_feedback") or "").strip()
        escalation_reason = str(raw_audit.get("escalation_reason") or "").strip()

        try:
            verified_count = max(0, int(raw_audit.get("verified_claims_count") or 0))
        except (TypeError, ValueError):
            verified_count = 0

        # Mandatory Conditional Routing Logic
        next_revision_count = current_revisions
        needs_human_review = False
        escalation_message = ""

        if llm_status == "escalate_human_review" or contradictions or missing_ev:
            final_status = "escalate_human_review"
            needs_human_review = True
            parts: List[str] = []
            if missing_ev:
                parts.append("Missing evidence in uploaded papers: " + "; ".join(missing_ev))
            if contradictions:
                parts.append("Irreconcilable contradictions detected: " + "; ".join(contradictions))
            if escalation_reason:
                parts.append(escalation_reason)
            elif feedback:
                parts.append(feedback)
            escalation_message = (
                "Human review required — automatic verification halted. " + " | ".join(parts)
                if parts
                else "Human review required due to insufficient or contradictory evidence."
            )
            routing_decision = "Escalate to Human Review (END)"

        elif unsupported or llm_status == "needs_revision":
            if current_revisions < MAX_REVISIONS:
                final_status = "needs_revision"
                next_revision_count = current_revisions + 1
                if not feedback:
                    feedback = (
                        "Please revise the draft analysis to fix or remove these unsupported claims: "
                        + "; ".join(unsupported)
                    )
                routing_decision = f"Route back to Analysis Agent for Revision #{next_revision_count}"
            else:
                final_status = "escalate_human_review"
                needs_human_review = True
                escalation_message = (
                    f"Human review required — unsupported claims persisted after {MAX_REVISIONS} "
                    f"automatic revision attempts: {'; '.join(unsupported) or feedback}"
                )
                routing_decision = "Max revisions reached -> Escalate to Human Review (END)"

        else:
            final_status = "approved"
            if verified_count == 0:
                verified_count = len(draft_analysis.get("published_findings") or [])
            if not feedback:
                feedback = "All claims, metrics, and citations verified against retrieved evidence."
            routing_decision = "Approved -> Finalize Comparison Report (END)"

        report = VerificationReportModel(
            status=final_status,
            verified_claims_count=verified_count,
            unsupported_claims=unsupported,
            contradictions_found=contradictions,
            missing_evidence=missing_ev,
            reviewer_feedback=feedback,
            escalation_reason=escalation_reason or escalation_message,
        ).model_dump()

        trace.append(
            {
                "step": len(trace) + 1,
                "agent": "Verification Agent",
                "role": "Independent Research Evidence Auditor",
                "inputs": {
                    "published_findings_count": len(draft_analysis.get("published_findings") or []),
                    "matrix_rows_count": len(draft_analysis.get("comparison_matrix") or []),
                    "revision_count": current_revisions,
                },
                "work_performed": (
                    f"Audited {len(draft_analysis.get('published_findings') or [])} findings and "
                    f"{len(draft_analysis.get('comparison_matrix') or [])} matrix rows against "
                    f"{len(retrieved_evidence)} retrieved evidence passages."
                ),
                "outputs": report,
                "verification_result": final_status,
                "routing_decision": routing_decision,
            }
        )

        return {
            "verification_report": report,
            "revision_count": next_revision_count,
            "needs_human_review": needs_human_review,
            "escalation_message": escalation_message,
            "agent_trace": trace,
        }

    return verification_agent_node
