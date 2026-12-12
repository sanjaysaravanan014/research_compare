# Compare — Multi-Agent Research Paper Comparison Assistant

**Compare** is a stateful multi-agent Retrieval-Augmented Generation (RAG) workspace built with **LangGraph**, **Google Gemini**, **ChromaDB**, **PyMuPDF**, **Pydantic**, and **Streamlit**. Upload multiple academic PDFs simultaneously, retrieve balanced evidence across every paper, synthesize structured cross-paper comparisons with exact page and section citations, detect incomparable experimental setups, and export verified reports.
DEMO-https://researchcompare-wskn6xru92cmy7wxer95t7.streamlit.app/
---

## 1. Overview & Key Features

Single-paper QA tools break down when comparing multiple research papers side by side:
- Long papers crowd out shorter papers in naive top-k vector search.
- LLMs frequently mix directly reported benchmark metrics with interpretive commentary.
- Metrics from incompatible datasets, backbones, or evaluation protocols are wrongly ranked against one another.
- Models tend to hallucinate missing measurements instead of refusing to fabricate.

**Compare** addresses these through a **three-agent LangGraph pipeline**:
- **Multi-PDF Ingestion (`researchmate/pdf.py`):** Extracts multiple academic PDFs using PyMuPDF with 1-based page numbers, automatic title extraction, and section detection (`Abstract`, `Introduction`, `Methodology`, `Experiments`, `Results`, `Limitations`, etc.).
- **Local & Cloud Embeddings (`researchmate/rag.py`):** Supports offline **Local ONNX (`all-MiniLM-L6-v2`)** embeddings by default (zero API rate limits) as well as **Gemini (`models/gemini-embedding-001`)** with automatic `429 RESOURCE_EXHAUSTED` retry/backoff.
- **Balanced Multi-Paper Retrieval:** `retrieve_across_papers()` queries ChromaDB separately per `doc_id` so every uploaded paper receives fair representation.
- **Epistemic Separation:** Separates **Published Findings** (with `[Paper | p. X | Section]` badges) from **Analytical Interpretation**, **Incomparable Results**, and the **Methods & Reported Results** matrix.
- **Self-Correction & Escalation:** The Verification Agent audits every claim and citation, routes flawed drafts back to the Analysis Agent (up to 2 automatic revisions), and escalates missing or contradictory evidence to a **Human Review Escalation Panel**.
- **Exportable Reports:** One-click **Download Report (.md)** and **Download Matrix (.csv)** from the comparison results view.

---

## 2. Agent Pipeline

| Agent | Role | Responsibilities |
| :--- | :--- | :--- |
| **1. Retrieval Agent** | Evidence Retrieval | Decomposes the query into 2–4 focused sub-queries, runs balanced per-paper ChromaDB queries, deduplicates by `chunk_id`, and computes per-paper coverage. |
| **2. Analysis Agent** | Cross-Paper Synthesis | Generates structured `published_findings`, `analytical_interpretation`, `incomparable_results`, and `comparison_matrix` using Pydantic validation. |
| **3. Verification Agent** | Evidence Auditor | Verifies cited papers/pages against retrieved passages, checks numbers and contradictions, and routes to `approved`, `needs_revision`, or `escalate_human_review`. |

---

## 3. Local Setup & Running

Requires **Python 3.11 or 3.12**.

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
source .venv/bin/activate

# 2. Install dependencies
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

# 3. Configure environment variables (optional — you can also enter the key in the sidebar)
cp .env.example .env
# Edit .env and set GEMINI_API_KEY

# 4. Run the Streamlit app
python -m streamlit run app.py
```

Run automated tests:

```bash
python -m pytest -v
```

---

## 4. Streamlit Community Cloud Deployment (Recommended)

1. Push this repository to a GitHub repository.
2. Sign in to [Streamlit Community Cloud](https://share.streamlit.io/) and click **New app**.
3. Select your GitHub repository, branch (`main`), and main file (`app.py`).
4. Open **App Settings -> Secrets** and add:
   ```toml
   GEMINI_API_KEY = "your_actual_gemini_api_key"
   GEMINI_MODEL = "gemini-3.5-flash-lite"
   ```
5. Click **Deploy**.

> **Note:** Streamlit Community Cloud uses an ephemeral filesystem; local `./chroma_db` storage resets when the container restarts. Users can re-index uploaded PDFs or click **Load Sample Papers** in the Research Library.

---

## 5. Docker Deployment (Optional)

```bash
docker build -t compare-app .
docker run --rm -p 8501:8501 -e GEMINI_API_KEY="your_actual_gemini_api_key" compare-app
```

Then open `http://localhost:8501` in your browser.
