"""Gemini LLM invocation utilities and structured prompts for PaperCompare AI."""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional

from google import genai
from google.genai import types

from researchmate.config import (
    DEFAULT_API_TIMEOUT,
    DEFAULT_MAX_RETRIES,
    MODEL_FALLBACKS,
    resolve_gemini_api_key,
    settings,
)
from researchmate.rag import (
    GenerationError,
    MissingAPIKeyError,
    _build_http_options,
    format_actionable_error,
)


SUBQUERY_SYSTEM_PROMPT = """You are the Retrieval Agent (Research Evidence Retrieval Specialist) for PaperCompare AI.
Given a user's cross-paper comparison request and a list of indexed research papers, decompose the request into 2 to 4 focused semantic search sub-queries.

Rules:
- Cover key comparison dimensions implied by the user query (e.g., architecture & methodology, retrieval/training mechanisms, datasets & benchmarks, evaluation metrics & reported scores).
- Keep the sub-queries faithful to the exact metrics, hardware, or concepts asked by the user so the vector search genuinely tests whether those details exist in the papers.
- Do NOT invent metrics or paper claims.

Return ONLY valid JSON matching:
{"sub_queries": ["query 1", "query 2", "query 3"]}"""


ANALYSIS_SYSTEM_PROMPT = """You are the Analysis Agent (Cross-Paper Research Analysis Specialist) for PaperCompare AI.
Your job is to produce an evidence-grounded, scientifically rigorous comparison across the indexed research papers using ONLY the supplied retrieved evidence.

CRITICAL RULES:
1. NEVER fabricate metrics, scores, datasets, page numbers, section names, hardware benchmarks, or CO2 emissions.
2. Strictly separate:
   - `published_findings`: Direct facts, reported numbers, datasets, baselines, and claims explicitly present in the retrieved evidence. Every item MUST include an exact citation `[Paper Title, Page X, Section Y]` using metadata from the retrieved evidence.
   - `analytical_interpretation`: Your cross-paper synthesis covering similarities, differences, methodological strengths, limitations, performance trade-offs, architectural differences, and research implications.
3. Mandatory Incomparability Detection:
   - Populate `incomparable_results` whenever papers evaluate on different datasets, different metrics (e.g., F1 vs Exact Match), different LLM backbones, different few-shot/zero-shot settings, different training corpora, or different evaluation protocols.
   - Explain clearly why those results cannot be directly ranked as equivalent.
4. `comparison_matrix`:
   - Every row MUST have exact keys: "Method", "Dataset/Benchmark", "Key Metric", "Reported Score", "Citation".
   - Every row must trace directly to retrieved evidence. If no comparable quantitative metrics exist for a requested aspect, keep the matrix strictly to what IS reported in the evidence.
5. If the user asks for specific measurements (such as H100 latency in ms or training CO2 emissions) that are NOT present in ANY retrieved evidence, explicitly list them in `unreported_aspects` and do NOT invent values.
6. If `reviewer_feedback` is provided from a previous verification pass, directly fix every flagged unsupported claim or inaccurate citation.

Return ONLY valid JSON matching:
{
  "published_findings": [
    {
      "claim": "string",
      "paper_title": "string",
      "doc_id": "string",
      "page": 1,
      "section": "string",
      "citation": "[Paper Title, Page 1, Section ...]"
    }
  ],
  "analytical_interpretation": "string",
  "incomparable_results": [
    {
      "papers_involved": "string",
      "differing_dimensions": "string",
      "reason": "string",
      "limitation": "string"
    }
  ],
  "comparison_matrix": [
    {
      "Method": "string",
      "Dataset/Benchmark": "string",
      "Key Metric": "string",
      "Reported Score": "string",
      "Citation": "[Paper Title, Page 1, Section ...]"
    }
  ],
  "unreported_aspects": ["string"]
}"""


VERIFICATION_SYSTEM_PROMPT = """You are the Verification Agent (Independent Research Evidence Auditor) for PaperCompare AI.
Your job is to rigorously audit `draft_analysis` against the raw `retrieved_evidence` and the original `user_query`.

Check ALL of the following:
1. Does every reported number, metric, dataset name, and finding in `published_findings` and `comparison_matrix` actually appear in `retrieved_evidence`?
2. Are numerical values, dataset names, metrics, paper titles, page numbers, and section names accurate?
3. Are analytical conclusions supported by the retrieved evidence?
4. Did the analysis wrongly rank or equate incomparable experimental setups?
5. Did the user request specific measurements, hardware specs, or facts (e.g., NVIDIA H100 latency, CO2 emissions) that are completely absent from ALL retrieved evidence?
6. Are there irreconcilable empirical contradictions across the papers?

ROUTING DECISION RULES:
- Use `"escalate_human_review"` if the user asked for specific information/measurements missing from all retrieved papers (`missing_evidence` non-empty), OR if there are irreconcilable contradictions (`contradictions_found` non-empty), OR if unsupported claims persist on retry.
- Use `"needs_revision"` if there are unsupported claims, inaccurate numbers, or wrong citations that CAN be corrected using the retrieved evidence (and revision_count < 2). Provide concrete `reviewer_feedback` telling the Analysis Agent exactly what to remove or fix.
- Use `"approved"` ONLY when all important claims, numbers, and citations in `draft_analysis` are verified against `retrieved_evidence` and no requested core measurement is missing.

Return ONLY valid JSON matching:
{
  "status": "approved | needs_revision | escalate_human_review",
  "verified_claims_count": 0,
  "unsupported_claims": ["string"],
  "contradictions_found": ["string"],
  "missing_evidence": ["string"],
  "reviewer_feedback": "string",
  "escalation_reason": "string"
}"""


def parse_json_response(raw_text: str) -> Any:
    """Parse JSON from an LLM response, stripping markdown fences and minor trailing commas."""
    if not raw_text or not raw_text.strip():
        raise ValueError("Empty LLM response; expected JSON.")

    text = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", text, re.IGNORECASE)
    if fence_match:
        text = fence_match.group(1).strip()

    # Try direct parse first (and with trailing comma cleanup)
    for candidate_text in (text, re.sub(r",\s*([}\]])", r"\1", text)):
        try:
            return json.loads(candidate_text)
        except json.JSONDecodeError:
            pass

    # Extract first {...} or [...] block
    obj_start = text.find("{")
    arr_start = text.find("[")
    candidates = [i for i in (obj_start, arr_start) if i != -1]
    if candidates:
        start = min(candidates)
        end_char = "}" if text[start] == "{" else "]"
        end = text.rfind(end_char)
        if end > start:
            snippet = text[start : end + 1]
            snippet = re.sub(r",\s*([}\]])", r"\1", snippet)
            return json.loads(snippet)

    raise ValueError(f"Could not parse JSON from LLM output: {text[:240]}")


def call_gemini_text(
    system_prompt: str,
    user_prompt: str,
    api_key: Optional[str] = None,
    model: Optional[str] = None,
    timeout: float = DEFAULT_API_TIMEOUT,
    max_retries: int = DEFAULT_MAX_RETRIES,
    temperature: float = 0.1,
    json_mode: bool = True,
) -> str:
    """Call Google Gemini via google-genai SDK with strict 25s timeout and max_retries=1."""
    key = resolve_gemini_api_key(api_key)
    if not key:
        raise MissingAPIKeyError(
            "Gemini API key is not configured. Please provide GEMINI_API_KEY in .env, Streamlit Secrets, or the sidebar."
        )

    client = genai.Client(
        api_key=key,
        http_options=_build_http_options(timeout, max_retries),
    )

    primary = model or settings.gemini_model
    candidate_models: List[str] = []
    for m in [primary, *MODEL_FALLBACKS]:
        if m and m not in candidate_models:
            candidate_models.append(m)

    last_error: Optional[Exception] = None
    active_model = primary
    for model_name in candidate_models:
        active_model = model_name
        try:
            config_kwargs: Dict[str, Any] = {
                "system_instruction": system_prompt,
                "temperature": temperature,
            }
            if json_mode:
                config_kwargs["response_mime_type"] = "application/json"

            response = client.models.generate_content(
                model=model_name,
                contents=user_prompt,
                config=types.GenerateContentConfig(**config_kwargs),
            )
            if response and response.text:
                return response.text
            if response and getattr(response, "candidates", None):
                first = response.candidates[0]
                if getattr(first, "content", None) and getattr(first.content, "parts", None):
                    parts = [p.text for p in first.content.parts if getattr(p, "text", None)]
                    if parts:
                        return "".join(parts)
        except Exception as exc:
            last_error = exc
            err_str = str(exc).lower()
            if any(
                kw in err_str
                for kw in (
                    "401",
                    "unauthenticated",
                    "api key not valid",
                    "api_key_invalid",
                    "access_token",
                    "403",
                    "permission_denied",
                    "resource_exhausted",
                    "429",
                    "timeout",
                    "timed out",
                    "deadline",
                    "504",
                )
            ):
                raise GenerationError(
                    format_actionable_error(exc, api_key=key, model_name=model_name)
                ) from exc

            if any(
                kw in err_str
                for kw in ("not found", "404", "model_not_found", "deprecated", "unknown model")
            ):
                continue

            if json_mode and ("400" in err_str or "invalid_argument" in err_str or "mime" in err_str):
                try:
                    response = client.models.generate_content(
                        model=model_name,
                        contents=user_prompt,
                        config=types.GenerateContentConfig(
                            system_instruction=system_prompt,
                            temperature=temperature,
                        ),
                    )
                    if response and response.text:
                        return response.text
                except Exception as inner_exc:
                    last_error = inner_exc
                    continue

            raise GenerationError(
                format_actionable_error(exc, api_key=key, model_name=model_name)
            ) from exc

    raise GenerationError(
        format_actionable_error(
            last_error or RuntimeError("All candidate Gemini models failed."),
            api_key=key,
            model_name=active_model,
        )
    )


def call_gemini_json(
    system_prompt: str,
    user_prompt: str,
    api_key: Optional[str] = None,
    model: Optional[str] = None,
    timeout: float = DEFAULT_API_TIMEOUT,
    max_retries: int = DEFAULT_MAX_RETRIES,
) -> Any:
    """Invoke Gemini and parse the returned JSON payload."""
    raw = call_gemini_text(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        api_key=api_key,
        model=model,
        timeout=timeout,
        max_retries=max_retries,
        temperature=0.1,
        json_mode=True,
    )
    try:
        return parse_json_response(raw)
    except Exception as exc:
        # Retry once without strict JSON mime if formatting failed, or return raw error context
        raise ValueError(f"Malformed JSON from Gemini ({model or settings.gemini_model}): {exc}") from exc
