"""Multi-agent LangGraph package for PaperCompare AI."""

from researchmate.agents.analysis_agent import make_analysis_node
from researchmate.agents.graph import (
    build_comparison_graph,
    route_after_verification,
    run_comparison_pipeline,
)
from researchmate.agents.retrieval_agent import (
    compute_evidence_coverage,
    decompose_query_into_subqueries,
    make_retrieval_node,
)
from researchmate.agents.state import ComparisonState, create_initial_state
from researchmate.agents.verification_agent import MAX_REVISIONS, make_verification_node

__all__ = [
    "ComparisonState",
    "MAX_REVISIONS",
    "build_comparison_graph",
    "compute_evidence_coverage",
    "create_initial_state",
    "decompose_query_into_subqueries",
    "make_analysis_node",
    "make_retrieval_node",
    "make_verification_node",
    "route_after_verification",
    "run_comparison_pipeline",
]
