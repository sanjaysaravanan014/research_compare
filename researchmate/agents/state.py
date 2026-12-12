"""Shared LangGraph state and Pydantic schemas for PaperCompare AI."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional, TypedDict
from pydantic import BaseModel, ConfigDict, Field


VerificationStatus = Literal[
    "approved",
    "needs_revision",
    "escalate_human_review",
]


class RetrievedEvidenceItem(BaseModel):
    """Structured evidence passage retrieved from ChromaDB."""

    doc_id: str
    paper_title: str
    page: int = Field(ge=1)
    section: str = "General"
    chunk_id: str = ""
    text: str
    score: float = 0.0
    citation: str = ""


class PublishedFindingModel(BaseModel):
    """Fact or empirical result directly reported in an indexed paper."""

    claim: str
    paper_title: str = ""
    doc_id: str = ""
    page: int = Field(default=1, ge=1)
    section: str = "General"
    citation: str = ""


class IncomparableResultModel(BaseModel):
    """Warning explaining why two or more reported results cannot be directly compared."""

    papers_involved: str
    differing_dimensions: str
    reason: str
    limitation: str


class ComparisonMatrixRowModel(BaseModel):
    """Single row of the cross-paper comparison matrix."""

    model_config = ConfigDict(populate_by_name=True)

    method: str = Field(alias="Method", default="")
    dataset_benchmark: str = Field(alias="Dataset/Benchmark", default="")
    key_metric: str = Field(alias="Key Metric", default="")
    reported_score: str = Field(alias="Reported Score", default="")
    citation: str = Field(alias="Citation", default="")

    def to_row_dict(self) -> Dict[str, str]:
        return {
            "Method": self.method,
            "Dataset/Benchmark": self.dataset_benchmark,
            "Key Metric": self.key_metric,
            "Reported Score": self.reported_score,
            "Citation": self.citation,
        }


class DraftAnalysisModel(BaseModel):
    """Structured comparison output produced by the Analysis Agent."""

    published_findings: List[PublishedFindingModel] = Field(default_factory=list)
    analytical_interpretation: str = ""
    incomparable_results: List[IncomparableResultModel] = Field(default_factory=list)
    comparison_matrix: List[Dict[str, str]] = Field(default_factory=list)
    unreported_aspects: List[str] = Field(default_factory=list)


class VerificationReportModel(BaseModel):
    """Structured audit report produced by the Verification Agent."""

    status: VerificationStatus = "approved"
    verified_claims_count: int = Field(default=0, ge=0)
    unsupported_claims: List[str] = Field(default_factory=list)
    contradictions_found: List[str] = Field(default_factory=list)
    missing_evidence: List[str] = Field(default_factory=list)
    reviewer_feedback: str = ""
    escalation_reason: str = ""


class ComparisonState(TypedDict, total=False):
    """Complete shared state passed between Retrieval, Analysis, and Verification agents."""

    # A. User Input and Retrieval Information
    user_query: str
    indexed_papers: List[Dict[str, Any]]
    sub_queries: List[str]
    retrieved_evidence: List[Dict[str, Any]]
    evidence_coverage: Dict[str, Any]

    # B. Draft Analysis
    draft_analysis: Dict[str, Any]

    # C. Verification Report
    verification_report: Dict[str, Any]

    # D. Execution and Human Review State
    revision_count: int
    needs_human_review: bool
    escalation_message: str
    agent_trace: List[Dict[str, Any]]


def create_initial_state(
    user_query: str,
    indexed_papers: Optional[List[Dict[str, Any]]] = None,
) -> ComparisonState:
    """Create a clean, initialized ComparisonState for a LangGraph invocation."""
    return ComparisonState(
        user_query=user_query.strip(),
        indexed_papers=list(indexed_papers or []),
        sub_queries=[],
        retrieved_evidence=[],
        evidence_coverage={},
        draft_analysis={
            "published_findings": [],
            "analytical_interpretation": "",
            "incomparable_results": [],
            "comparison_matrix": [],
            "unreported_aspects": [],
        },
        verification_report={
            "status": "approved",
            "verified_claims_count": 0,
            "unsupported_claims": [],
            "contradictions_found": [],
            "missing_evidence": [],
            "reviewer_feedback": "",
        },
        revision_count=0,
        needs_human_review=False,
        escalation_message="",
        agent_trace=[],
    )
