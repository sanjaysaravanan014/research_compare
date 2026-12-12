"""Agent 1 — Retrieval Agent (Research Evidence Retrieval Specialist)."""

from __future__ import annotations

import json
from typing import Any, Callable, Dict, List, Optional

from researchmate.agents.state import ComparisonState
from researchmate.prompts import SUBQUERY_SYSTEM_PROMPT, call_gemini_json, parse_json_response
from researchmate.rag import RAGError, get_collection_inventory, retrieve_across_papers


def _fallback_sub_queries(user_query: str) -> List[str]:
    """Generate 2-4 deterministic, query-faithful sub-queries without inventing concepts."""
    q = user_query.strip()
    if not q:
        return []
    return [
        q,
        f"{q} methodology architecture training strategy",
        f"{q} datasets benchmarks evaluation metrics results",
    ]


def decompose_query_into_subqueries(
    user_query: str,
    indexed_papers: List[Dict[str, Any]],
    llm_fn: Optional[Callable[[str, str], Any]] = None,
) -> List[str]:
    """Use Gemini (or injected llm_fn) to decompose user_query into 2-4 focused sub-queries."""
    papers_summary = "\n".join(
        f"- {p.get('paper_title', p.get('doc_id'))} (file: {p.get('doc_id')}, pages: {p.get('page_count', 0)})"
        for p in indexed_papers
    )
    user_prompt = (
        f"Indexed Papers ({len(indexed_papers)}):\n{papers_summary or 'None'}\n\n"
        f"User Comparison Query:\n{user_query}\n\n"
        "Generate 2 to 4 focused semantic search sub-queries covering architecture/methodology, "
        "retrieval/training mechanisms, datasets/benchmarks, and evaluation metrics/results as relevant."
    )

    caller = llm_fn or call_gemini_json
    try:
        resp = caller(SUBQUERY_SYSTEM_PROMPT, user_prompt)
        if isinstance(resp, str):
            resp = parse_json_response(resp)
        if isinstance(resp, dict) and isinstance(resp.get("sub_queries"), list):
            cleaned = [str(s).strip() for s in resp["sub_queries"] if str(s).strip()]
            if 2 <= len(cleaned) <= 4:
                return cleaned
            if len(cleaned) > 4:
                return cleaned[:4]
            if len(cleaned) == 1:
                return [cleaned[0], user_query.strip()] if cleaned[0] != user_query.strip() else _fallback_sub_queries(user_query)[:2]
        elif isinstance(resp, list):
            cleaned = [str(s).strip() for s in resp if str(s).strip()]
            if len(cleaned) >= 2:
                return cleaned[:4]
    except RAGError:
        raise
    except Exception:
        pass

    return _fallback_sub_queries(user_query)


def compute_evidence_coverage(
    indexed_papers: List[Dict[str, Any]],
    evidence: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Compute per-paper retrieval counts and flag missing or insufficient evidence."""
    per_paper: Dict[str, Dict[str, Any]] = {}
    missing_or_insufficient: List[str] = []

    for paper in indexed_papers:
        doc_id = str(paper.get("doc_id", ""))
        paper_title = str(paper.get("paper_title") or doc_id)
        total_indexed_chunks = int(paper.get("chunk_count") or 0)
        paper_chunks = [e for e in evidence if e.get("doc_id") == doc_id]
        count = len(paper_chunks)
        max_score = max((float(e.get("score", 0.0)) for e in paper_chunks), default=0.0)
        pages_covered = sorted({int(e.get("page", 1)) for e in paper_chunks})

        if count == 0:
            status = "missing"
            missing_or_insufficient.append(doc_id)
        elif count == 1 and total_indexed_chunks > 1:
            status = "insufficient"
            missing_or_insufficient.append(doc_id)
        else:
            status = "covered"

        per_paper[doc_id] = {
            "paper_title": paper_title,
            "retrieved_chunks": count,
            "max_score": round(max_score, 4),
            "pages_covered": pages_covered,
            "status": status,
        }

    return {
        "total_papers": len(indexed_papers),
        "total_chunks": len(evidence),
        "per_paper": per_paper,
        "missing_or_insufficient_papers": missing_or_insufficient,
        "has_sufficient_coverage": len(indexed_papers) > 0 and len(missing_or_insufficient) == 0 and len(evidence) > 0,
    }


def make_retrieval_node(
    collection: Optional[Any] = None,
    embedding_function: Optional[Any] = None,
    llm_fn: Optional[Callable[[str, str], Any]] = None,
    top_k_per_paper: int = 3,
    max_total_chunks: int = 12,
):
    """Create the LangGraph node function for Agent 1 (Retrieval Agent)."""

    def retrieval_agent_node(state: ComparisonState) -> Dict[str, Any]:
        user_query = (state.get("user_query") or "").strip()
        indexed_papers = list(state.get("indexed_papers") or [])
        if not indexed_papers:
            indexed_papers = get_collection_inventory(collection=collection).get("indexed_papers", [])

        trace = list(state.get("agent_trace") or [])

        if not indexed_papers:
            coverage = compute_evidence_coverage([], [])
            trace.append(
                {
                    "step": len(trace) + 1,
                    "agent": "Retrieval Agent",
                    "role": "Research Evidence Retrieval Specialist",
                    "inputs": {"user_query": user_query, "indexed_papers": 0},
                    "work_performed": "Checked ChromaDB collection inventory; no indexed papers found.",
                    "outputs": {"sub_queries": [], "retrieved_chunks": 0, "coverage": coverage},
                    "verification_result": "N/A",
                    "routing_decision": "Proceed to Analysis Agent (empty collection)",
                }
            )
            return {
                "indexed_papers": [],
                "sub_queries": [],
                "retrieved_evidence": [],
                "evidence_coverage": coverage,
                "agent_trace": trace,
            }

        sub_queries = decompose_query_into_subqueries(
            user_query=user_query,
            indexed_papers=indexed_papers,
            llm_fn=llm_fn,
        )

        # Retrieve balanced chunks across all indexed papers for each sub-query and deduplicate by chunk_id
        deduped_by_chunk_id: Dict[str, Dict[str, Any]] = {}
        doc_ids = [p["doc_id"] for p in indexed_papers]

        for sq in sub_queries:
            batch = retrieve_across_papers(
                query=sq,
                top_k_per_paper=top_k_per_paper,
                collection=collection,
                embedding_function=embedding_function,
                doc_ids=doc_ids,
            )
            for item in batch:
                cid = str(item.get("chunk_id") or "")
                if not cid:
                    continue
                if cid not in deduped_by_chunk_id or float(item.get("score", 0.0)) > float(
                    deduped_by_chunk_id[cid].get("score", 0.0)
                ):
                    deduped_by_chunk_id[cid] = item

        # Balanced round-robin selection across papers capped at max_total_chunks (default 12)
        per_paper_sorted: Dict[str, List[Dict[str, Any]]] = {}
        for p in indexed_papers:
            did = p["doc_id"]
            paper_items = [ev for ev in deduped_by_chunk_id.values() if ev.get("doc_id") == did]
            paper_items.sort(key=lambda x: (-float(x.get("score", 0.0)), int(x.get("page", 1))))
            per_paper_sorted[did] = paper_items[: max(1, top_k_per_paper)]

        retrieved_evidence: List[Dict[str, Any]] = []
        round_idx = 0
        while len(retrieved_evidence) < max_total_chunks:
            added_this_round = False
            for p in indexed_papers:
                did = p["doc_id"]
                bucket = per_paper_sorted.get(did) or []
                if round_idx < len(bucket):
                    retrieved_evidence.append(bucket[round_idx])
                    added_this_round = True
                    if len(retrieved_evidence) >= max_total_chunks:
                        break
            if not added_this_round:
                break
            round_idx += 1

        coverage = compute_evidence_coverage(indexed_papers, retrieved_evidence)

        trace.append(
            {
                "step": len(trace) + 1,
                "agent": "Retrieval Agent",
                "role": "Research Evidence Retrieval Specialist",
                "inputs": {
                    "user_query": user_query,
                    "indexed_papers": [p.get("doc_id") for p in indexed_papers],
                },
                "work_performed": (
                    f"Decomposed query into {len(sub_queries)} sub-queries and executed balanced "
                    f"per-paper ChromaDB retrieval (top_k_per_paper={top_k_per_paper}) with chunk_id deduplication."
                ),
                "outputs": {
                    "sub_queries": sub_queries,
                    "retrieved_chunks": len(retrieved_evidence),
                    "per_paper_counts": {
                        k: v["retrieved_chunks"] for k, v in coverage["per_paper"].items()
                    },
                    "missing_or_insufficient_papers": coverage["missing_or_insufficient_papers"],
                },
                "verification_result": "N/A",
                "routing_decision": "Proceed to Analysis Agent",
            }
        )

        return {
            "indexed_papers": indexed_papers,
            "sub_queries": sub_queries,
            "retrieved_evidence": retrieved_evidence,
            "evidence_coverage": coverage,
            "agent_trace": trace,
        }

    return retrieval_agent_node
