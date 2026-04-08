import os
import csv
from datetime import datetime
from src.config import OUTPUT_DIR, ensure_dirs
from src.orchestrator.schemas import AnalysisResult

def update_dashboard_csv(dataset_path: str, analysis: AnalysisResult, report_path: str) -> str:
    ensure_dirs()
    dashboard_path = os.path.join(OUTPUT_DIR, "dashboard.csv")
    exists = os.path.exists(dashboard_path)

    row = {
        "timestamp_utc": datetime.utcnow().isoformat(),
        "dataset": os.path.basename(dataset_path),
        "summary": analysis.executive_summary[:200],
        "findings_count": len(analysis.key_findings),
        "citations_count": len(analysis.lecture_support),
        "report_path": report_path,
    }

    fieldnames = list(row.keys())

    with open(dashboard_path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        if not exists:
            w.writeheader()
        w.writerow(row)

    return dashboard_path
