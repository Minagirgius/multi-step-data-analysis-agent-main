import os
import json
from typing import List, Dict, Any, Optional

import requests
from pydantic import ValidationError

from src.orchestrator.schemas import EDAResult, Citation, AnalysisResult

SYSTEM_PROMPT = """You are the Analyst Agent for a Data Analysis Report pipeline.

You will receive:
- user_query
- EDAResult (computed from CSV): numbers, summaries, correlations, and chart paths
- citations from PDF lectures (each has source/page/snippet)
- external_context (from an API tool)

You MUST return STRICT JSON matching the AnalysisResult schema:
{
  "executive_summary": "...",
  "key_findings": ["..."],
  "cleaning_recommendations": ["..."],
  "lecture_support": [{"source":"file.pdf","page":1,"snippet":"..."}],
  "external_context": {...},
  "limitations": ["..."]
}

Grounding rules:
- If you make a claim that comes from lectures, it must be supported by at least one citation.
- If citations list is empty, do NOT claim lecture support. Mention that no lecture support was found.
- Prefer concise bullets. No markdown. Output JSON only.
"""


def _rules_summary(user_query: str, eda: EDAResult, citations: List[Citation], external_context: Dict[str, Any]) -> AnalysisResult:
    shape = eda.shape
    missing_total = sum(eda.missing.values())
    top_numeric_cols = list(eda.numeric_summary.keys())[:3]
    top_cat_cols = list(eda.categorical_top.keys())[:2]

    findings = []
    findings.append(f"Dataset has {shape[0]} rows and {shape[1]} columns.")
    if missing_total > 0:
        findings.append(f"Missing values detected: {missing_total} total across columns.")
    if top_numeric_cols:
        findings.append(f"Numeric columns profiled: {', '.join(top_numeric_cols)}.")
    if top_cat_cols:
        findings.append(f"Top categories inspected: {', '.join(top_cat_cols)}.")
    if eda.correlations:
        findings.append("Correlation matrix computed for numeric columns (see report).")

    if citations:
        findings.append(f"Lecture support retrieved from {len(set(c.source for c in citations))} PDF(s) with citations.")
    else:
        findings.append("No lecture support found for this query (PDF folder may be empty or content not relevant).")

    cleaning = []
    if missing_total > 0:
        cleaning.append("Handle missing values: drop, impute (mean/median for numeric; mode for categorical), or forward-fill for time series.")
    cleaning.append("Check duplicates and remove if needed.")
    cleaning.append("Validate datatypes (dates, numeric parsing) and enforce consistent formats.")
    cleaning.append("Detect outliers (IQR/Z-score) and decide whether to cap, transform (log), or investigate.")
    if citations:
        cleaning.append("Use the cited lecture snippets as methodology justification in documentation/review.")

    limitations = []
    limitations.append("Insights are based on descriptive analysis (EDA). Causal claims are not made.")
    if not citations:
        limitations.append("Lecture-grounded methodology was not retrieved; no lecture-based claims were included.")
    if external_context.get("source") == "fallback_local_time":
        limitations.append("External API context used fallback due to connectivity/API limitations.")

    executive = "Automated EDA + citation-grounded (when available) methodology summary generated."

    return AnalysisResult(
        executive_summary=executive,
        key_findings=findings,
        cleaning_recommendations=cleaning,
        lecture_support=citations,
        external_context=external_context or {},
        limitations=limitations,
    )


def _extract_json(text: str) -> Optional[dict]:
    if not text:
        return None
    try:
        return json.loads(text)
    except Exception:
        pass

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        candidate = text[start:end+1]
        try:
            return json.loads(candidate)
        except Exception:
            return None
    return None


def _ollama_chat(messages: List[Dict[str, str]]) -> str:
    host = os.getenv("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
    model = os.getenv("OLLAMA_MODEL", "llama3.1")
    url = f"{host}/api/chat"

    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
        "options": {"temperature": 0.2}
    }
    r = requests.post(url, json=payload, timeout=60)
    r.raise_for_status()
    data = r.json()
    return (data.get("message") or {}).get("content", "")


def analyze_with_llm_or_rules(
    user_query: str,
    eda: EDAResult,
    citations: List[Citation],
    external_context: Dict[str, Any]
) -> AnalysisResult:
    """Pluggable analysis layer.

    Modes:
    - ANALYSIS_MODE=rules  (default, no LLM required)
    - ANALYSIS_MODE=ollama (calls local Ollama model)

    Any parsing/validation failure falls back to rules.
    """
    mode = os.getenv("ANALYSIS_MODE", "rules").lower().strip()

    if mode == "rules":
        return _rules_summary(user_query, eda, citations, external_context)

    if mode == "ollama":
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps({
                "user_query": user_query,
                "eda": eda.model_dump(),
                "citations": [c.model_dump() for c in citations],
                "external_context": external_context,
            }, ensure_ascii=False)}
        ]
        try:
            raw = _ollama_chat(messages)
            obj = _extract_json(raw)
            if obj is None:
                return _rules_summary(user_query, eda, citations, external_context)
            try:
                return AnalysisResult.model_validate(obj)
            except ValidationError:
                return _rules_summary(user_query, eda, citations, external_context)
        except Exception:
            return _rules_summary(user_query, eda, citations, external_context)

    return _rules_summary(user_query, eda, citations, external_context)
