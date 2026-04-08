import os
from typing import Dict, Any
import json
from src.orchestrator.schemas import Artifacts

def artifact_success(artifacts: Artifacts) -> Dict[str, Any]:
    return {
        "report_exists": os.path.exists(artifacts.report_path),
        "dashboard_exists": os.path.exists(artifacts.dashboard_path),
        "email_exists": os.path.exists(artifacts.email_draft_path),
        "run_log_exists": os.path.exists(artifacts.run_log_path),
        "cleaned_dataset_exists": (os.path.exists(artifacts.cleaned_dataset_path) if artifacts.cleaned_dataset_path else False),
        "preprocess_pipeline_exists": (os.path.exists(artifacts.preprocess_pipeline_path) if artifacts.preprocess_pipeline_path else False),
        "readable_dataset_exists": (os.path.exists(artifacts.readable_dataset_path) if getattr(artifacts, "readable_dataset_path", None) else False),
    }

def runlog_checks(run_log_path: str) -> Dict[str, Any]:
    try:
        with open(run_log_path, "r", encoding="utf-8") as f:
            payload = json.load(f)
    except Exception as e:
        return {"run_log_readable": False, "error": type(e).__name__}

    analysis = payload.get("analysis", {}) or {}
    citations = analysis.get("lecture_support", []) or []
    external_context = analysis.get("external_context", {}) or {}
    timings = payload.get("timings_ms", {}) or {}
    preprocess = payload.get("preprocess", {}) or {}

    return {
        "run_log_readable": True,
        "citations_count": len(citations),
        "has_external_context": bool(external_context),
        "has_timings": bool(timings),
        "has_preprocess": bool(preprocess),
    }
