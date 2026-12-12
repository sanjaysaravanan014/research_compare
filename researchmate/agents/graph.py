"""LangGraph stateful workflow orchestrating Retrieval, Analysis, and Verification agents."""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional

from langgraph.graph import END, START, StateGraph

from researchmate.agents.analysis_agent import make_analysis_node
from researchmate.agents.retrieval_agent import make_retrieval_node
from researchmate.agents.state import ComparisonState, create_initial_state
from researchmate.agents.verification_agent import MAX_REVISIONS, make_verification_node


def route_after_verification(state: ComparisonState) -> str:
    """Conditional routing decision after the Verification Agent executes."""
    report = state.get("verification_report") or {}
    status = str(report.get("status") or "approved")
    revision_count = int(state.get("revision_count") or 0)

    if status == "needs_revision" and revision_count <= MAX_REVISIONS:
        return "needs_revision"
    if status == "escalate_human_review":
        return "escalate_human_review"
    return "approved"


def build_comparison_graph(
    collection: Optional[Any] = None,
    embedding_function: Optional[Any] = None,
    llm_fn: Optional[Callable[[str, str], Any]] = None,
    retrieval_llm_fn: Optional[Callable[[str, str], Any]] = None,
    analysis_llm_fn: Optional[Callable[[str, str], Any]] = None,
    verification_llm_fn: Optional[Callable[[str, str], Any]] = None,
    top_k_per_paper: int = 3,
    max_total_chunks: int = 12,
):
    """Compile the three-agent PaperCompare AI LangGraph StateGraph."""
    workflow = StateGraph(ComparisonState)

    retrieval_node = make_retrieval_node(
        collection=collection,
        embedding_function=embedding_function,
        llm_fn=retrieval_llm_fn or llm_fn,
        top_k_per_paper=top_k_per_paper,
        max_total_chunks=max_total_chunks,
    )
    analysis_node = make_analysis_node(
        llm_fn=analysis_llm_fn or llm_fn,
    )
    verification_node = make_verification_node(
        llm_fn=verification_llm_fn or llm_fn,
    )

    workflow.add_node("retrieval_agent", retrieval_node)
    workflow.add_node("analysis_agent", analysis_node)
    workflow.add_node("verification_agent", verification_node)

    workflow.add_edge(START, "retrieval_agent")
    workflow.add_edge("retrieval_agent", "analysis_agent")
    workflow.add_edge("analysis_agent", "verification_agent")
    workflow.add_conditional_edges(
        "verification_agent",
        route_after_verification,
        {
            "needs_revision": "analysis_agent",
            "escalate_human_review": END,
            "approved": END,
        },
    )

    return workflow.compile()


def run_comparison_pipeline(
    user_query: str,
    indexed_papers: Optional[List[Dict[str, Any]]] = None,
    collection: Optional[Any] = None,
    embedding_function: Optional[Any] = None,
    llm_fn: Optional[Callable[[str, str], Any]] = None,
    retrieval_llm_fn: Optional[Callable[[str, str], Any]] = None,
    analysis_llm_fn: Optional[Callable[[str, str], Any]] = None,
    verification_llm_fn: Optional[Callable[[str, str], Any]] = None,
    top_k_per_paper: int = 3,
    max_total_chunks: int = 12,
    recursion_limit: int = 15,
) -> ComparisonState:
    """Execute the full multi-agent comparison pipeline and return final ComparisonState."""
    graph = build_comparison_graph(
        collection=collection,
        embedding_function=embedding_function,
        llm_fn=llm_fn,
        retrieval_llm_fn=retrieval_llm_fn,
        analysis_llm_fn=analysis_llm_fn,
        verification_llm_fn=verification_llm_fn,
        top_k_per_paper=top_k_per_paper,
        max_total_chunks=max_total_chunks,
    )
    initial_state = create_initial_state(
        user_query=user_query,
        indexed_papers=indexed_papers,
    )
    final_state = graph.invoke(initial_state, config={"recursion_limit": recursion_limit})
    return final_state
