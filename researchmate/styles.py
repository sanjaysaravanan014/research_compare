"""Warm editorial UI/UX styling and HTML components for PaperCompare."""

from __future__ import annotations

import html
from typing import Any, Dict, List


CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

:root {
    --bg-page: #FAF9F6;
    --bg-surface: #FFFFFF;
    --bg-subtle: #F4F2ED;
    --border-subtle: #E5E2DC;
    --border-strong: #D5D0C7;
    --accent-espresso: #2C221B;
    --accent-espresso-hover: #3E3027;
    --text-primary: #241F1A;
    --text-secondary: #5C554E;
    --text-muted: #7C746B;
    --green-bg: #E3F5E8;
    --green-text: #166534;
    --green-border: #BBE6C6;
    --amber-bg: #FEF3C7;
    --amber-text: #92400E;
    --amber-border: #FDE68A;
    --rose-bg: #FEE2E2;
    --rose-text: #991B1B;
    --rose-border: #FECACA;
}

.stApp {
    background-color: var(--bg-page) !important;
    color: var(--text-primary) !important;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
}

section[data-testid="stSidebar"] {
    background-color: #F4F2ED !important;
    border-right: 1px solid var(--border-subtle) !important;
}

/* Sleek black top header bar & hide Deploy button */
header[data-testid="stHeader"] {
    background-color: #141210 !important;
    border-bottom: 1px solid #2A2622 !important;
    color: #FAF9F6 !important;
}

header[data-testid="stHeader"] button,
header[data-testid="stHeader"] svg {
    color: #FAF9F6 !important;
    fill: #FAF9F6 !important;
}

header[data-testid="stHeader"]::after {
    content: "Compare  ·  Research Workspace";
    position: absolute;
    left: 3.5rem;
    top: 50%;
    transform: translateY(-50%);
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    font-size: 0.92rem;
    font-weight: 600;
    letter-spacing: -0.01em;
    color: #FAF9F6;
    pointer-events: none;
}

[data-testid="stAppDeployButton"],
.stDeployButton,
#MainMenu {
    display: none !important;
}

.block-container {
    max-width: 1140px !important;
    padding-top: 4.2rem !important;
    padding-bottom: 3rem !important;
}

/* Clean editorial card containers */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background: var(--bg-surface) !important;
    border: 1px solid var(--border-subtle) !important;
    border-radius: 12px !important;
    box-shadow: 0 1px 2px rgba(36, 31, 26, 0.03) !important;
    padding: 0.45rem 0.65rem !important;
}

/* Secondary buttons (Sample papers, Clear, Demo pills) */
button[kind="secondary"],
div[data-testid="stButton"] > button[kind="secondary"] {
    background: var(--bg-surface) !important;
    border: 1px solid var(--border-strong) !important;
    color: var(--text-primary) !important;
    border-radius: 8px !important;
    font-weight: 500 !important;
    font-size: 0.85rem !important;
    white-space: normal !important;
    height: auto !important;
    min-height: 2.35rem !important;
    line-height: 1.25 !important;
    padding: 0.4rem 0.75rem !important;
    transition: background-color 0.15s ease, border-color 0.15s ease !important;
}

button[kind="secondary"] p,
div[data-testid="stButton"] > button[kind="secondary"] p {
    white-space: normal !important;
    line-height: 1.25 !important;
}

button[kind="secondary"]:hover,
div[data-testid="stButton"] > button[kind="secondary"]:hover {
    background: var(--bg-subtle) !important;
    border-color: #B8B1A6 !important;
    color: var(--text-primary) !important;
}

/* Primary espresso action buttons */
button[kind="primary"],
div[data-testid="stButton"] > button[kind="primary"],
div[data-testid="stFormSubmitButton"] > button[kind="primary"] {
    background: var(--accent-espresso) !important;
    border: 1px solid var(--accent-espresso) !important;
    color: #FFFFFF !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
    font-size: 0.88rem !important;
    min-height: 2.5rem !important;
    box-shadow: none !important;
    transition: background-color 0.15s ease !important;
}

button[kind="primary"]:hover,
div[data-testid="stButton"] > button[kind="primary"]:hover,
div[data-testid="stFormSubmitButton"] > button[kind="primary"]:hover {
    background: var(--accent-espresso-hover) !important;
    border-color: var(--accent-espresso-hover) !important;
}

button[kind="primary"]:disabled,
div[data-testid="stButton"] > button[kind="primary"]:disabled {
    background: #C7C1B8 !important;
    border-color: #C7C1B8 !important;
    color: #FAF9F6 !important;
}

/* Top breadcrumb bar */
.pc-topbar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding-bottom: 0.85rem;
    margin-bottom: 1rem;
    border-bottom: 1px solid var(--border-subtle);
}

.pc-topbar-brand {
    display: flex;
    align-items: center;
    gap: 0.55rem;
    font-size: 0.9rem;
    color: var(--text-primary);
}

.pc-hero {
    margin: 0 0 1.1rem;
    padding: 1.3rem 1.5rem;
    border-radius: 12px;
    background: var(--bg-surface);
    border: 1px solid var(--border-subtle);
    box-shadow: 0 1px 2px rgba(36, 31, 26, 0.03);
}

.vc-badge {
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    padding: 0.22rem 0.62rem;
    border-radius: 6px;
    font-size: 0.75rem;
    font-weight: 500;
    background: var(--bg-subtle);
    color: var(--text-secondary);
    border: 1px solid var(--border-subtle);
}

.vc-badge-green {
    background: var(--green-bg);
    color: var(--green-text);
    border: 1px solid var(--green-border);
}

.vc-badge-amber {
    background: var(--amber-bg);
    color: var(--amber-text);
    border: 1px solid var(--amber-border);
}

.vc-badge-rose {
    background: var(--rose-bg);
    color: var(--rose-text);
    border: 1px solid var(--rose-border);
}

.vc-pulse-dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: #16A34A;
    display: inline-block;
}

.vc-paper-pill {
    display: flex;
    flex-direction: column;
    gap: 0.2rem;
    padding: 0.72rem 0.9rem;
    border-radius: 8px;
    background: var(--bg-subtle);
    border: 1px solid var(--border-subtle);
    margin-bottom: 0.5rem;
}

.pc-card {
    padding: 0.95rem 1.1rem;
    border-radius: 10px;
    background: var(--bg-surface);
    border: 1px solid var(--border-subtle);
    margin-bottom: 0.65rem;
}

.pc-card-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.75rem;
    flex-wrap: wrap;
    margin-bottom: 0.45rem;
}

.pc-citation-meta {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.74rem;
    color: var(--text-muted);
}

.pc-warning-card {
    padding: 1rem 1.15rem;
    border-radius: 10px;
    background: var(--bg-surface);
    border: 1px solid var(--border-subtle);
    margin-bottom: 0.75rem;
}

.pc-escalation-card {
    padding: 1.15rem 1.3rem;
    border-radius: 10px;
    background: #FFF5F5;
    border: 1px solid var(--rose-border);
    margin-bottom: 1rem;
}

.vc-stepper {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 0.75rem;
    margin: 0.35rem 0 1.25rem;
}

@media (max-width: 768px) {
    .vc-stepper {
        grid-template-columns: 1fr;
    }
}

.vc-step-node {
    padding: 0.85rem 1rem;
    border-radius: 10px;
    background: var(--bg-surface);
    border: 1px solid var(--border-subtle);
}

.pc-section-head {
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    gap: 0.75rem;
    flex-wrap: wrap;
    margin: 1.1rem 0 0.55rem;
}

.pc-section-title {
    font-size: 1.02rem;
    font-weight: 600;
    color: var(--text-primary);
}

.pc-section-sub {
    font-size: 0.8rem;
    color: var(--text-muted);
}

/* Clean file uploader dropzone */
section[data-testid="stFileUploaderDropzone"] {
    background-color: #F9F8F5 !important;
    border: 1px dashed #D5D0C7 !important;
    border-radius: 10px !important;
    padding: 0.85rem 1rem !important;
}

section[data-testid="stFileUploaderDropzone"]:hover {
    border-color: #9E9589 !important;
    background-color: #F4F2ED !important;
}
</style>
"""


def get_topbar_html(indexed_count: int = 0, has_result: bool = False) -> str:
    """Render minimal workspace status strip."""
    right_label = (
        f'<span class="vc-badge vc-badge-green"><span class="vc-pulse-dot"></span> Report Ready</span>'
        if has_result
        else f'<span class="vc-badge">{indexed_count} paper(s) indexed</span>'
    )
    return f"""
    <div class="pc-topbar">
      <div class="pc-topbar-brand">
        <span style="font-weight:700;">Compare</span>
        <span style="color:#A8A095;">/</span>
        <span style="color:#6E675F;">Workspace</span>
      </div>
      <div>{right_label}</div>
    </div>
    """


def get_hero_header_html(active_model: str = "gemini-3.5-flash-lite") -> str:
    """Render the clean warm-editorial Hero Header."""
    return """
    <div class="vc-hero">
      <div style="font-size:1.45rem; font-weight:700; color:#241F1A; letter-spacing:-0.02em; line-height:1.2;">
        Compare
      </div>
      <div style="font-size:0.88rem; color:#6E675F; margin-top:0.2rem;">
        Multi-Agent Research Paper Comparison &amp; Verification Engine
      </div>
    </div>
    """


def get_paper_pills_html(inventory: List[Dict[str, Any]]) -> str:
    """Render clean cards for every indexed paper in the Document Hub."""
    cards: List[str] = []
    for paper in inventory:
        title = html.escape(str(paper.get("paper_title") or paper.get("doc_id") or "Untitled"))
        doc_id = html.escape(str(paper.get("doc_id") or ""))
        pages = int(paper.get("page_count") or 0)
        chunks = int(paper.get("chunk_count") or 0)
        cards.append(
            f"""
            <div class="vc-paper-pill">
              <div style="display:flex; justify-content:space-between; align-items:flex-start; gap:0.6rem;">
                <span style="font-size:0.88rem; font-weight:600; color:#241F1A; line-height:1.3;">{title}</span>
                <span class="vc-badge vc-badge-green" style="font-size:0.7rem; padding:0.12rem 0.48rem; white-space:nowrap;">
                  {pages}p · {chunks} chunks
                </span>
              </div>
              <div style="font-size:0.74rem; color:#6E675F; font-family:'JetBrains Mono', monospace;">
                {doc_id}
              </div>
            </div>
            """
        )
    return "\n".join(cards)


def get_pipeline_stepper_html(result: Dict[str, Any]) -> str:
    """Render compact 3-column agent status strip."""
    trace = result.get("agent_trace") or []
    agents_ran = {step.get("agent") for step in trace}
    revision_count = int(result.get("revision_count") or 0)
    v_report = result.get("verification_report") or {}
    v_status = str(v_report.get("status") or "approved")
    needs_hr = bool(result.get("needs_human_review"))

    draft = result.get("draft_analysis") or {}
    chunks_count = len(result.get("retrieved_evidence") or [])
    subq_count = len(result.get("sub_queries") or [])
    findings_count = len(draft.get("published_findings") or [])
    incomp_count = len(draft.get("incomparable_results") or [])
    verified_count = int(v_report.get("verified_claims_count") or 0)

    s1_dot = "#16A34A" if "Retrieval Agent" in agents_ran else "#A8A095"
    s1_meta = f"{chunks_count} evidence passages across {subq_count} sub-queries"

    if "Analysis Agent" not in agents_ran:
        s2_dot = "#A8A095"
    elif revision_count > 0:
        s2_dot = "#D97706"
    else:
        s2_dot = "#16A34A"
    s2_meta = f"{findings_count} findings · {incomp_count} comparability flags"

    if "Verification Agent" not in agents_ran:
        s3_dot = "#A8A095"
    elif needs_hr or v_status == "escalate_human_review":
        s3_dot = "#DC2626"
    elif v_status == "needs_revision":
        s3_dot = "#D97706"
    else:
        s3_dot = "#16A34A"
    s3_meta = f"{verified_count} claims & citations verified"

    return f"""
    <div class="vc-stepper">
      <div class="vc-step-node">
        <div style="display:flex; align-items:center; gap:0.45rem; font-weight:600; font-size:0.86rem; color:#241F1A;">
          <span style="width:7px; height:7px; border-radius:50%; background:{s1_dot}; display:inline-block;"></span>
          Retrieval Agent
        </div>
        <div style="font-size:0.78rem; color:#6E675F; margin-top:0.25rem;">{html.escape(s1_meta)}</div>
      </div>
      <div class="vc-step-node">
        <div style="display:flex; align-items:center; gap:0.45rem; font-weight:600; font-size:0.86rem; color:#241F1A;">
          <span style="width:7px; height:7px; border-radius:50%; background:{s2_dot}; display:inline-block;"></span>
          Analysis Agent
        </div>
        <div style="font-size:0.78rem; color:#6E675F; margin-top:0.25rem;">{html.escape(s2_meta)}</div>
      </div>
      <div class="vc-step-node">
        <div style="display:flex; align-items:center; gap:0.45rem; font-weight:600; font-size:0.86rem; color:#241F1A;">
          <span style="width:7px; height:7px; border-radius:50%; background:{s3_dot}; display:inline-block;"></span>
          Verification Agent
        </div>
        <div style="font-size:0.78rem; color:#6E675F; margin-top:0.25rem;">{html.escape(s3_meta)}</div>
      </div>
    </div>
    """
