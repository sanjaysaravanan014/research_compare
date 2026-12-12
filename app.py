"""PaperCompare AI — Multi-Agent Research Paper Comparison Assistant."""

from __future__ import annotations

import html
import os
from typing import Any, Dict, List

import pandas as pd
import streamlit as st

from researchmate.agents.graph import run_comparison_pipeline
from researchmate.config import MODEL_FALLBACKS, settings
from researchmate.pdf import PDFProcessingError
from researchmate.rag import (
    EmbeddingError,
    MissingAPIKeyError,
    RAGError,
    clear_collection,
    format_actionable_error,
    get_collection_inventory,
    index_papers,
    verify_api_key,
)
from researchmate.styles import (
    CUSTOM_CSS,
    get_hero_header_html,
    get_paper_pills_html,
    get_pipeline_stepper_html,
    get_topbar_html,
)

SAMPLE_PAPER_PATHS = [
    os.path.join("sample_papers", "lewis2020_rag.pdf"),
    os.path.join("sample_papers", "gao2022_hyde.pdf"),
    os.path.join("sample_papers", "asai2023_selfrag.pdf"),
]

MATRIX_COLUMNS = [
    "Method",
    "Dataset/Benchmark",
    "Key Metric",
    "Reported Score",
    "Citation",
]


st.set_page_config(
    page_title="Compare · Multi-Agent Research Assistant",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.html(CUSTOM_CSS)


def _init_session_state() -> None:
    defaults = {
        "comparison_result": None,
        "last_query": "",
        "query_input": "",
        "human_reviews": {},
        "last_index_message": None,
        "last_error_message": None,
        "last_query_error": None,
        "api_verify_result": None,
        "user_embedding_provider": "local",
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _has_valid_api_key() -> bool:
    key = settings.gemini_api_key
    return bool(
        key
        and key.strip()
        not in ("", "your_api_key_here", "your_gemini_api_key_here", "replace-with-your-gemini-api-key")
    )


def _run_indexing(files_payload: List[Any], source_label: str) -> None:
    st.session_state["last_error_message"] = None
    st.session_state["last_query_error"] = None
    st.session_state["last_index_message"] = None

    with st.status(f"Indexing {source_label}...", expanded=True) as status_box:
        def on_progress(stage: str, message: str, elapsed: float) -> None:
            status_box.write(f"[{elapsed:.1f}s] {message}")

        try:
            summary = index_papers(files_payload, progress_callback=on_progress)
            indexed = len([p for p in summary["papers"] if p["status"] == "indexed"])
            already = len([p for p in summary["papers"] if p["status"] == "Already indexed"])
            total_chunks = summary["total_chunks_added"]
            status_box.update(
                label=f"Processed {len(summary['papers'])} papers ({total_chunks} new chunks, {already} already indexed)",
                state="complete",
                expanded=False,
            )
            st.session_state["last_index_message"] = (
                f"Processed {len(summary['papers'])} paper(s): "
                f"{indexed} newly indexed ({total_chunks} chunks embedded), {already} Already indexed."
            )
        except (PDFProcessingError, MissingAPIKeyError, EmbeddingError, RAGError) as exc:
            err_msg = format_actionable_error(exc)
            status_box.update(label="Indexing failed", state="error", expanded=True)
            status_box.error(err_msg)
            st.session_state["last_error_message"] = err_msg
        except Exception as exc:
            err_msg = format_actionable_error(exc)
            status_box.update(label="Indexing failed", state="error", expanded=True)
            status_box.error(err_msg)
            st.session_state["last_error_message"] = err_msg


def _execute_comparison(query_text: str) -> None:
    st.session_state["last_error_message"] = None
    st.session_state["last_query_error"] = None
    st.session_state["last_index_message"] = None

    clean_query = (query_text or "").strip()
    if not clean_query:
        st.session_state["last_query_error"] = "Please enter a research comparison query first."
        return

    if not _has_valid_api_key():
        st.session_state["last_query_error"] = (
            "Gemini API key is required. Configure GEMINI_API_KEY in .env / Streamlit Secrets, "
            "or enter a key under 'Session API Key' in the sidebar."
        )
        return

    inventory = get_collection_inventory().get("indexed_papers", [])
    if not inventory:
        st.session_state["last_query_error"] = (
            "No papers are indexed in ChromaDB yet. Upload PDFs or click "
            "'Load 3 Sample RAG Papers' in the Document Hub above."
        )
        return

    st.session_state["last_query"] = clean_query

    with st.status("Running 3-Agent LangGraph Comparison Pipeline...", expanded=True) as run_status:
        run_status.write("1. Retrieval Agent decomposing query and querying ChromaDB per paper (top_k=3, max 12 chunks)...")
        run_status.write("2. Analysis Agent synthesizing evidence-grounded comparison...")
        run_status.write("3. Verification Agent auditing claims, citations, and evidence completeness...")
        try:
            result = run_comparison_pipeline(
                user_query=clean_query,
                indexed_papers=inventory,
                top_k_per_paper=3,
                max_total_chunks=12,
            )
            st.session_state["comparison_result"] = result
            v_status = (result.get("verification_report") or {}).get("status", "unknown")
            revisions = int(result.get("revision_count") or 0)
            run_status.update(
                label=f"Pipeline finished · Status: {v_status} · Revisions: {revisions}",
                state="complete" if v_status == "approved" else "error" if result.get("needs_human_review") else "complete",
                expanded=False,
            )
        except Exception as exc:
            err_msg = format_actionable_error(exc)
            run_status.update(label="Multi-agent pipeline failed", state="error", expanded=True)
            run_status.error(err_msg)
            st.session_state["last_query_error"] = err_msg


def _render_sidebar() -> None:
    """Minimal sidebar for model selection and session API key."""
    with st.sidebar:
        st.markdown("### Model & API Key")
        model_choices = list(MODEL_FALLBACKS)
        current_model = settings.gemini_model
        if current_model not in model_choices:
            model_choices.insert(0, current_model)

        st.html(
            f"""
            <div style="display:flex; flex-wrap:wrap; gap:0.4rem; margin-bottom:0.65rem;">
              <span class="vc-badge {'vc-badge-green' if _has_valid_api_key() else 'vc-badge-amber'}">
                {'API Key Ready' if _has_valid_api_key() else 'API Key Needed'}
              </span>
              <span class="vc-badge">{html.escape(current_model)}</span>
            </div>
            """
        )

        selected_model = st.selectbox(
            "Model Override",
            options=model_choices,
            index=model_choices.index(current_model),
            key="sidebar_model_select",
        )
        if selected_model != st.session_state.get("user_gemini_model"):
            st.session_state["user_gemini_model"] = selected_model

        emb_options = ["local", "gemini"]
        emb_labels = {
            "local": "Local · all-MiniLM-L6-v2 (Zero Rate Limits)",
            "gemini": "Gemini · gemini-embedding-001",
        }
        current_emb = settings.embedding_provider
        selected_emb = st.selectbox(
            "Embedding Engine",
            options=emb_options,
            index=emb_options.index(current_emb),
            format_func=lambda k: emb_labels[k],
            help="Local embeddings run offline with zero API rate limits. Gemini uses your API quota.",
            key="sidebar_embedding_provider_select",
        )
        if selected_emb != st.session_state.get("user_embedding_provider"):
            st.session_state["user_embedding_provider"] = selected_emb
            st.session_state["comparison_result"] = None
            st.rerun()

        with st.expander("Session API Key", expanded=not _has_valid_api_key()):
            entered_key = st.text_input(
                "Gemini API Key (Session Only)",
                type="password",
                value=st.session_state.get("user_gemini_api_key", ""),
                placeholder="Enter key for this session...",
                help="Overrides .env / Secrets immediately for this browser session; never written to disk.",
                key="sidebar_api_key_input",
            )
            clean_entered = (entered_key or "").strip()
            if clean_entered:
                st.session_state["user_gemini_api_key"] = clean_entered
            elif "user_gemini_api_key" in st.session_state and entered_key == "":
                st.session_state["user_gemini_api_key"] = ""

            if st.button("Verify Key", type="secondary", use_container_width=True, key="sidebar_verify_key_btn"):
                with st.spinner("Testing Gemini LLM & Embedding endpoints..."):
                    st.session_state["api_verify_result"] = verify_api_key(
                        api_key=settings.gemini_api_key,
                        llm_model=settings.gemini_model,
                        embedding_model=settings.gemini_embedding_model,
                    )

            verify_res = st.session_state.get("api_verify_result")
            if verify_res:
                llm_badge_cls = "vc-badge-green" if verify_res["llm_ok"] else "vc-badge-rose"
                emb_badge_cls = "vc-badge-green" if verify_res["embedding_ok"] else "vc-badge-rose"
                st.html(
                    f"""
                    <div style="display:flex; flex-direction:column; gap:0.35rem; margin-top:0.35rem;">
                      <span class="vc-badge {llm_badge_cls}">
                        {'✓' if verify_res['llm_ok'] else '✕'} LLM: {html.escape(verify_res['llm_model'])}
                      </span>
                      <span class="vc-badge {emb_badge_cls}">
                        {'✓' if verify_res['embedding_ok'] else '✕'} Embeddings: {html.escape(verify_res['embedding_model'])}
                      </span>
                    </div>
                    """
                )
                if not verify_res["llm_ok"]:
                    st.caption(verify_res["llm_detail"])
                if not verify_res["embedding_ok"]:
                    st.caption(verify_res["embedding_detail"])


def _render_document_hub() -> None:
    """Clean two-column Research Library & Upload Hub."""
    with st.container(border=True):
        st.html(
            """
            <div style="display:flex; align-items:baseline; justify-content:space-between; flex-wrap:wrap;
                        gap:0.5rem; padding-bottom:0.65rem; margin-bottom:0.75rem; border-bottom:1px solid #E5E2DC;">
              <div>
                <div style="font-size:1.05rem; font-weight:650; color:#241F1A; letter-spacing:-0.01em;">
                  Research Library
                </div>
                <div style="font-size:0.82rem; color:#6E675F; margin-top:0.15rem;">
                  Upload academic PDFs to index them into your local collection for cross-paper comparison.
                </div>
              </div>
              <span class="vc-badge">PDF · Max 200 MB</span>
            </div>
            """
        )

        left_col, right_col = st.columns([1.0, 1.15], gap="large")

        with left_col:
            st.html(
                '<div style="font-size:0.86rem; font-weight:600; color:#241F1A; margin-bottom:0.35rem;">Upload PDFs</div>'
            )
            uploaded_files = st.file_uploader(
                "Drag & drop PDFs here",
                type=["pdf"],
                accept_multiple_files=True,
                label_visibility="collapsed",
                help="Select two or more academic PDFs to extract, chunk, and index.",
                key="main_multi_pdf_uploader",
            )
            if uploaded_files:
                st.caption(f"{len(uploaded_files)} file(s) staged for indexing")
            if st.button(
                "Index Uploaded PDFs",
                type="primary",
                use_container_width=True,
                disabled=not uploaded_files,
            ):
                _run_indexing(uploaded_files, f"{len(uploaded_files)} uploaded PDF(s)")

        with right_col:
            inventory = get_collection_inventory().get("indexed_papers", [])
            status_cls = "vc-badge-green" if inventory else ""
            status_txt = f"{len(inventory)} indexed" if inventory else "Empty"
            st.html(
                f"""
                <div style="display:flex; align-items:center; justify-content:space-between; margin-bottom:0.45rem;">
                  <span style="font-size:0.86rem; font-weight:600; color:#241F1A;">Active Collection</span>
                  <span class="vc-badge {status_cls}">{status_txt}</span>
                </div>
                """
            )

            if inventory:
                st.html(get_paper_pills_html(inventory))
            else:
                st.info("No papers indexed yet. Upload PDFs on the left or load sample papers below.")

            btn_col1, btn_col2 = st.columns(2)
            samples_exist = all(os.path.exists(p) for p in SAMPLE_PAPER_PATHS)
            with btn_col1:
                if st.button(
                    "Load Sample Papers",
                    type="secondary",
                    use_container_width=True,
                    disabled=not samples_exist,
                ):
                    _run_indexing(SAMPLE_PAPER_PATHS, "3 sample papers")
            with btn_col2:
                if st.button(
                    "Clear Collection",
                    type="secondary",
                    use_container_width=True,
                    disabled=not inventory,
                ):
                    clear_collection()
                    st.session_state["comparison_result"] = None
                    st.session_state["last_index_message"] = "Cleared all papers from collection."
                    st.rerun()

        if st.session_state.get("last_index_message"):
            st.success(st.session_state["last_index_message"])
        if st.session_state.get("last_error_message"):
            st.error(st.session_state["last_error_message"])


def _render_query_and_demo_card() -> None:
    """Clean Cross-Paper Comparison Query Card."""
    with st.container(border=True):
        st.html(
            """
            <div style="margin-bottom:0.5rem;">
              <div style="font-size:1.02rem; font-weight:650; color:#241F1A; letter-spacing:-0.01em;">
                Comparison Query
              </div>
              <div style="font-size:0.82rem; color:#6E675F; margin-top:0.12rem;">
                Ask a cross-paper question to compare methods, benchmarks, and methodological differences.
              </div>
            </div>
            """
        )

        with st.form("comparison_query_form", border=False):
            query_val = st.text_area(
                "Cross-Paper Comparison Query",
                value=st.session_state.get("query_input", ""),
                placeholder="e.g., Compare the retrieval mechanisms, training strategies, datasets, and reported results across all indexed papers...",
                label_visibility="collapsed",
                height=92,
            )
            run_clicked = st.form_submit_button("Run Multi-Agent Comparison", type="primary", use_container_width=True)
            if run_clicked:
                st.session_state["query_input"] = query_val
                _execute_comparison(query_val)

        if st.session_state.get("last_query_error"):
            st.error(st.session_state["last_query_error"])


def _render_human_review_card(result: Dict[str, Any]) -> None:
    if not result.get("needs_human_review"):
        return

    report = result.get("verification_report") or {}
    missing_ev = report.get("missing_evidence") or []
    contradictions = report.get("contradictions_found") or []
    reviewer_feedback = report.get("reviewer_feedback") or ""
    escalation_message = result.get("escalation_message") or report.get("escalation_reason") or ""

    st.markdown("#### 🚨 Human Review Escalation Required")
    st.html(
        f"""
        <div class="pc-escalation-card">
          <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.5rem; margin-bottom:0.55rem;">
            <span style="font-weight:700; color:#991B1B; font-size:0.98rem;">
              Automatic Verification Halted — Human Sign-Off Required
            </span>
            <span class="vc-badge vc-badge-rose">Status: {html.escape(str(report.get('status', 'escalate_human_review')))}</span>
          </div>
          <div style="color:#241F1A; font-size:0.9rem; line-height:1.55; margin-bottom:0.55rem;">
            {html.escape(escalation_message)}
          </div>
          <div style="color:#5C554E; font-size:0.83rem; line-height:1.45;">
            <strong>Limitation Statement:</strong> PaperCompare refuses to fabricate unmeasured numbers,
            missing hardware benchmarks, or artificial consensus across conflicting evidence.
          </div>
        </div>
        """
    )

    col_miss, col_conf = st.columns(2, gap="medium")
    with col_miss:
        st.markdown("**Missing Evidence Summary**")
        if missing_ev:
            for item in missing_ev:
                st.warning(item)
        else:
            st.caption("No missing evidence entries recorded.")
    with col_conf:
        st.markdown("**Contradictions & Auditor Notes**")
        if contradictions:
            for item in contradictions:
                st.error(item)
        if reviewer_feedback:
            st.info(reviewer_feedback)

    query_key = result.get("user_query") or st.session_state.get("last_query") or "default"
    saved_reviews = st.session_state.get("human_reviews", {})
    existing_review = saved_reviews.get(query_key, {})

    with st.container(border=True):
        st.markdown("**Human Reviewer Decision / Note (Inline Sign-Off)**")
        with st.form(key=f"human_review_form_{abs(hash(query_key))}", border=False):
            decision_options = [
                "Requires Further Review",
                "Rejected — Insufficient Evidence",
                "Human Approved with Caveats",
            ]
            default_idx = (
                decision_options.index(existing_review["decision"])
                if existing_review.get("decision") in decision_options
                else 0
            )
            c1, c2 = st.columns([1, 2])
            with c1:
                decision = st.selectbox("Reviewer Decision", options=decision_options, index=default_idx)
            with c2:
                note = st.text_input(
                    "Human Reviewer Decision / Note",
                    value=existing_review.get("note", ""),
                    placeholder="Record verification caveats, source page checks, or sign-off notes...",
                )
            if st.form_submit_button("Save Reviewer Sign-Off", type="primary"):
                st.session_state["human_reviews"][query_key] = {
                    "decision": decision,
                    "note": note.strip(),
                }
                st.success(
                    f"Saved sign-off: '{decision}' (automated verification status remains '{report.get('status')}')."
                )

    if query_key in st.session_state.get("human_reviews", {}):
        rec = st.session_state["human_reviews"][query_key]
        st.caption(f"Recorded Reviewer Sign-Off: **{rec['decision']}** | Note: {rec['note'] or 'None'}")


def _render_findings_cards(findings: List[Dict[str, Any]]) -> None:
    if not findings:
        st.info("No directly supported empirical findings were extracted for this query.")
        return
    for f in findings:
        claim_text = html.escape(str(f.get("claim", "")))
        paper_title = html.escape(str(f.get("paper_title") or f.get("doc_id") or "Unknown Paper"))
        page_num = int(f.get("page") or 1)
        section_name = html.escape(str(f.get("section") or "General"))
        st.html(
            f"""
            <div class="pc-card">
              <div class="pc-card-header">
                <span class="vc-badge vc-badge-green">Published Finding</span>
                <span class="pc-citation-meta">{paper_title} · p. {page_num} · {section_name}</span>
              </div>
              <div style="color:#241F1A; font-size:0.92rem; line-height:1.58;">{claim_text}</div>
            </div>
            """
        )


def _render_interpretation_card(interpretation: str) -> None:
    if not interpretation:
        st.info("No cross-paper analytical interpretation available.")
        return
    st.html(
        f"""
        <div class="pc-card">
          <div class="pc-card-header">
            <span class="vc-badge">Interpretation</span>
            <span class="pc-citation-meta">Analysis Agent synthesis · Separated from published findings</span>
          </div>
          <div style="color:#241F1A; font-size:0.92rem; line-height:1.62; white-space:pre-wrap;">{html.escape(interpretation)}</div>
        </div>
        """
    )


def _render_incomparable_grid(incomparable: List[Dict[str, Any]]) -> None:
    if not incomparable:
        return
    st.html(
        f"""
        <div class="pc-section-head">
          <span class="pc-section-title">Flagged results that cannot be directly compared</span>
          <span class="pc-section-sub">{len(incomparable)} methodological incompatibilities</span>
        </div>
        """
    )
    cols = st.columns(2, gap="medium")
    for idx, inc in enumerate(incomparable):
        papers_inv = html.escape(str(inc.get("papers_involved", "")))
        dims = html.escape(str(inc.get("differing_dimensions", "")))
        reason = html.escape(str(inc.get("reason", "")))
        limitation = html.escape(str(inc.get("limitation", "")))
        with cols[idx % 2]:
            st.html(
                f"""
                <div class="pc-warning-card">
                  <div class="pc-card-header">
                    <span style="font-weight:600; color:#241F1A; font-size:0.92rem;">{papers_inv}</span>
                    <span class="vc-badge vc-badge-amber">Cannot directly compare</span>
                  </div>
                  <div style="color:#5C554E; font-size:0.86rem; line-height:1.5; margin-bottom:0.45rem;">{reason}</div>
                  <div style="color:#7C746B; font-size:0.78rem; border-top:1px solid #E5E2DC; padding-top:0.4rem;">
                    <strong>Differing:</strong> {dims} · {limitation}
                  </div>
                </div>
                """
            )


def _build_matrix_csv(matrix: List[Dict[str, Any]]) -> str:
    if not matrix:
        return pd.DataFrame(columns=MATRIX_COLUMNS).to_csv(index=False)
    df = pd.DataFrame(matrix)
    for col in MATRIX_COLUMNS:
        if col not in df.columns:
            df[col] = ""
    return df[MATRIX_COLUMNS].to_csv(index=False)


def _build_markdown_report(query: str, result: Dict[str, Any]) -> str:
    draft = result.get("draft_analysis") or {}
    findings = draft.get("published_findings") or []
    interpretation = draft.get("analytical_interpretation") or ""
    incomparable = draft.get("incomparable_results") or []
    matrix = draft.get("comparison_matrix") or []
    unreported = draft.get("unreported_aspects") or []
    report = result.get("verification_report") or {}

    lines = [
        "# Compare — Multi-Agent Research Comparison Report",
        "",
        f"**Query:** {query or result.get('user_query') or 'N/A'}",
        f"**Verification Status:** {report.get('status', 'unknown')} "
        f"(Verified claims: {int(report.get('verified_claims_count') or 0)}, "
        f"Revisions: {int(result.get('revision_count') or 0)})",
        "",
        "## Methods & Reported Results",
        "",
    ]

    if matrix:
        lines.append("| " + " | ".join(MATRIX_COLUMNS) + " |")
        lines.append("| " + " | ".join(["---"] * len(MATRIX_COLUMNS)) + " |")
        for row in matrix:
            vals = [str(row.get(c, "")).replace("|", "\\|").replace("\n", " ") for c in MATRIX_COLUMNS]
            lines.append("| " + " | ".join(vals) + " |")
    else:
        lines.append("_No comparable quantitative matrix rows generated._")

    if incomparable:
        lines.extend(["", "## Flagged Results That Cannot Be Directly Compared", ""])
        for inc in incomparable:
            lines.append(f"- **{inc.get('papers_involved', '')}**: {inc.get('reason', '')} "
                         f"*(Differing: {inc.get('differing_dimensions', '')}; {inc.get('limitation', '')})*")

    lines.extend(["", "## Published Findings (Evidence-Grounded)", ""])
    if findings:
        for f in findings:
            title = f.get("paper_title") or f.get("doc_id") or "Unknown Paper"
            page = int(f.get("page") or 1)
            sec = f.get("section") or "General"
            lines.append(f"- {f.get('claim', '')} `[{title} · p. {page} · {sec}]`")
    else:
        lines.append("_No directly supported empirical findings extracted._")

    if interpretation:
        lines.extend(["", "## Analytical Interpretation", "", interpretation])

    if unreported:
        lines.extend(["", "## Unreported Aspects", ""])
        for item in unreported:
            lines.append(f"- {item}")

    return "\n".join(lines) + "\n"


def _render_tabbed_output(result: Dict[str, Any]) -> None:
    draft = result.get("draft_analysis") or {}
    findings = draft.get("published_findings") or []
    interpretation = draft.get("analytical_interpretation") or ""
    incomparable = draft.get("incomparable_results") or []
    matrix = draft.get("comparison_matrix") or []
    unreported = draft.get("unreported_aspects") or []
    evidence = result.get("retrieved_evidence") or []
    trace = result.get("agent_trace") or []
    report = result.get("verification_report") or {}

    exp_c1, exp_c2, _ = st.columns([1.2, 1.2, 3.0])
    with exp_c1:
        st.download_button(
            "Download Report (.md)",
            data=_build_markdown_report(st.session_state.get("last_query", ""), result),
            file_name="papercompare_report.md",
            mime="text/markdown",
            use_container_width=True,
        )
    with exp_c2:
        st.download_button(
            "Download Matrix (.csv)",
            data=_build_matrix_csv(matrix),
            file_name="papercompare_matrix.csv",
            mime="text/csv",
            use_container_width=True,
        )

    interp_count = 1 if interpretation else 0
    total_entries = len(findings) + interp_count

    tab_all, tab_findings, tab_interp, tab_audit = st.tabs(
        [
            f"All entries ({total_entries})",
            f"Published Findings ({len(findings)})",
            f"Interpretation ({interp_count})",
            "Audit & Trace",
        ]
    )

    with tab_all:
        st.html(
            """
            <div class="pc-section-head">
              <span class="pc-section-title">Methods &amp; reported results</span>
              <span class="pc-section-sub">Extracted by Analysis Agent · Verified against source passages</span>
            </div>
            """
        )
        if matrix:
            df = pd.DataFrame(matrix)
            for col in MATRIX_COLUMNS:
                if col not in df.columns:
                    df[col] = ""
            df = df[MATRIX_COLUMNS]
            st.dataframe(df, use_container_width=True, hide_index=True)
        else:
            st.info("No comparable quantitative matrix rows were generated from the retrieved evidence.")

        _render_incomparable_grid(incomparable)

        st.html(
            """
            <div class="pc-section-head">
              <span class="pc-section-title">Published findings vs. interpretation</span>
              <span class="pc-section-sub">Epistemic separation verified by Verification Agent</span>
            </div>
            """
        )
        _render_findings_cards(findings)
        if interpretation:
            _render_interpretation_card(interpretation)
        if unreported:
            st.warning("Unreported in Indexed Papers: " + " | ".join(unreported))

    with tab_findings:
        _render_findings_cards(findings)
        if unreported:
            st.warning("Unreported in Indexed Papers: " + " | ".join(unreported))

    with tab_interp:
        _render_interpretation_card(interpretation)
        _render_incomparable_grid(incomparable)

    with tab_audit:
        c1, c2, c3 = st.columns(3)
        c1.metric("Verification Status", str(report.get("status", "unknown")))
        c2.metric("Verified Claims", int(report.get("verified_claims_count") or 0))
        c3.metric("Revision Passes", int(result.get("revision_count") or 0))

        if report.get("reviewer_feedback"):
            st.info(f"Verification Auditor Feedback: {report['reviewer_feedback']}")

        st.markdown("#### Step-by-Step Agent Trace")
        for entry in trace:
            agent_name = entry.get("agent", "Agent")
            role = entry.get("role", "")
            step_num = entry.get("step", "")
            routing = entry.get("routing_decision", "")
            v_res = entry.get("verification_result", "N/A")
            with st.expander(
                f"Step {step_num} · {agent_name} ({role}) — {routing}",
                expanded=(agent_name == "Verification Agent"),
            ):
                col_a, col_b = st.columns(2)
                with col_a:
                    st.markdown("**Inputs Received**")
                    st.json(entry.get("inputs", {}))
                    st.markdown("**Work Performed**")
                    st.write(entry.get("work_performed", ""))
                with col_b:
                    st.markdown("**Outputs Generated**")
                    st.json(entry.get("outputs", {}))
                    st.markdown(f"**Verification Result:** `{v_res}`")
                    st.markdown(f"**Routing Decision:** `{routing}`")

        if evidence:
            with st.expander(f"Raw Retrieved Evidence ({len(evidence)} balanced chunks)", expanded=False):
                for idx, ev in enumerate(evidence, start=1):
                    st.markdown(f"**{idx}. `{ev.get('citation', '')}`** (similarity: `{ev.get('score', 0.0):.3f}`)")
                    st.caption(ev.get("text", ""))
                    if idx < len(evidence):
                        st.divider()


def main() -> None:
    _init_session_state()
    _render_sidebar()

    inventory = get_collection_inventory().get("indexed_papers", [])
    result = st.session_state.get("comparison_result")

    st.html(get_topbar_html(indexed_count=len(inventory), has_result=bool(result)))
    st.html(get_hero_header_html(settings.gemini_model))
    _render_document_hub()
    _render_query_and_demo_card()

    if result:
        st.html(get_pipeline_stepper_html(result))
        _render_human_review_card(result)
        _render_tabbed_output(result)


if __name__ == "__main__":
    main()
