import json
import os
from datetime import datetime
from typing import Optional

from .planner import make_plan
from .schemas import Artifacts, AnalysisResult, PreprocessResult
from src.config import ensure_dirs, RUNS_DIR, PROCESSED_DIR
from src.tools.csv_eda import run_eda
from src.tools.pdf_rag import retrieve_with_citations, build_or_load_index
from src.tools.api_tool import fetch_external_context
from src.tools.data_loader import read_table
from src.tools.preprocessing_tool import run_preprocessing
from src.llm.llm_interface import analyze_with_llm_or_rules
from src.tools.report_tool import build_report_pdf
from src.tools.dashboard_tool import update_dashboard_csv
from src.tools.email_tool import make_email_draft
from src.observability.tracing import timed, summarize_timings

def run_pipeline(user_query: str, data_path: str, target: Optional[str] = None, do_preprocess: bool = True) -> Artifacts:
    """Run the full agent pipeline.

    data_path: CSV or Excel
    target: optional target column for supervised-ready outputs
    """
    ensure_dirs()
    timings = {}
    plan = make_plan(user_query)

    # Step 1: EDA
    with timed("run_eda", timings):
        eda = run_eda(data_path, plan.chart_plan)

    # Step 2: RAG retrieve from PDFs (if any)
    with timed("rag_build_or_load_index", timings):
        build_or_load_index()
    with timed("rag_retrieve", timings):
        citations = retrieve_with_citations(plan.retrieve_query, top_k=6)

    # Step 3: External API context
    with timed("external_api", timings):
        external_context = fetch_external_context()

    # Step 4: Preprocessing engine (optional; exports cleaned dataset)
    preprocess = None
    pre_artifacts = None
    with timed("preprocessing_engine", timings):
        if do_preprocess:
            df = read_table(data_path)
            pre_artifacts, pre_decisions = run_preprocessing(
                df=df,
                out_dir=PROCESSED_DIR,
                input_path=data_path,
                target=target
            )
            preprocess = PreprocessResult(
                input_path=data_path,
                target=target,
                cleaned_x_path=pre_artifacts.cleaned_x_path,
                cleaned_xy_path=pre_artifacts.cleaned_xy_path,
                readable_cleaned_path=pre_artifacts.readable_cleaned_path,
                y_path=pre_artifacts.y_path,
                y_mapping_path=pre_artifacts.y_mapping_path,
                pipeline_json_path=pre_artifacts.pipeline_json_path,
                decisions=pre_decisions
            )

    # Step 5: Analysis (LLM optional)
    with timed("analysis", timings):
        analysis: AnalysisResult = analyze_with_llm_or_rules(user_query, eda, citations, external_context)

    # Step 6: Actions
    with timed("report_pdf", timings):
        report_path = build_report_pdf(user_query, eda, analysis, preprocess=preprocess)
    with timed("dashboard_update", timings):
        dashboard_path = update_dashboard_csv(data_path, analysis, report_path)
    with timed("email_draft", timings):
        email_path = make_email_draft(analysis, report_path)

    # Run log
    ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    run_log_path = os.path.join(RUNS_DIR, f"run_{ts}.json")
    with open(run_log_path, "w", encoding="utf-8") as f:
        json.dump({
            "query": user_query,
            "data_path": data_path,
            "target": target,
            "plan": plan.model_dump(),
            "eda": eda.model_dump(),
            "preprocess": (preprocess.model_dump() if preprocess else None),
            "analysis": analysis.model_dump(),
            "report_path": report_path,
            "dashboard_path": dashboard_path,
            "email_path": email_path,
            "citations_count": len(citations),
            "timings_ms": timings,
            "timings_summary": summarize_timings(timings),
        }, f, ensure_ascii=False, indent=2)

    return Artifacts(
        report_path=report_path,
        dashboard_path=dashboard_path,
        email_draft_path=email_path,
        run_log_path=run_log_path,
        cleaned_dataset_path=(pre_artifacts.cleaned_xy_path if pre_artifacts else None),
        preprocess_pipeline_path=(pre_artifacts.pipeline_json_path if pre_artifacts else None),
        readable_dataset_path=(pre_artifacts.readable_cleaned_path if pre_artifacts else None)
    )
