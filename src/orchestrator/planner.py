from typing import List
from .schemas import Plan, ChartSpec

def make_plan(user_query: str) -> Plan:
    q = user_query.lower()
    steps = [
        "load_csv",
        "run_eda",
        "retrieve_lecture_support",
        "fetch_external_context",
        "preprocessing_engine",
        "analyze_and_summarize",
        "generate_report_pdf",
        "update_dashboard",
        "generate_email_draft",
    ]

    chart_plan: List[ChartSpec] = []

    # Simple heuristic chart plan (safe defaults)
    chart_plan.append(ChartSpec(kind="corr", title="Correlation (numeric columns)"))
    chart_plan.append(ChartSpec(kind="hist", title="Distribution of numeric columns"))

    if "trend" in q or "time" in q or "date" in q:
        chart_plan.append(ChartSpec(kind="line", x="date", y="revenue", title="Revenue trend (if available)"))

    retrieve_query = user_query  # use full request as retrieval query

    return Plan(steps=steps, chart_plan=chart_plan, retrieve_query=retrieve_query)
