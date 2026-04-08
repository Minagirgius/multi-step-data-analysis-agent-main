import argparse
import os
from typing import Optional

from src.config import DOCS_DIR, CSV_DIR
from src.tools.pdf_rag import build_or_load_index
from src.orchestrator.runner import run_pipeline

def cmd_index(args):
    vs = build_or_load_index(force_rebuild=args.rebuild)
    if vs is None:
        print(f"No PDFs found in {DOCS_DIR}. Add PDFs then re-run.")
    else:
        print("RAG index built/loaded successfully.")

def cmd_run(args):
    data_path = args.data or args.csv
    if not data_path:
        raise ValueError("Please provide --data (csv/xlsx) or --csv.")
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Data file not found: {data_path}")

    artifacts = run_pipeline(args.query, data_path, target=args.target, do_preprocess=(not args.no_preprocess))
    print("\n=== DONE ===")
    print("Report:", artifacts.report_path)
    print("Dashboard:", artifacts.dashboard_path)
    print("Email draft:", artifacts.email_draft_path)
    print("Cleaned dataset (X+y):", artifacts.cleaned_dataset_path)
    print("Preprocess decisions:", artifacts.preprocess_pipeline_path)
    print("Run log:", artifacts.run_log_path)

def build_parser():
    p = argparse.ArgumentParser(description="Data Analysis + Preprocessing Agent (PDF RAG + Tabular EDA)")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_index = sub.add_parser("index", help="Build/load PDF RAG index from data/docs/")
    p_index.add_argument("--rebuild", action="store_true", help="Force rebuild index")
    p_index.set_defaults(func=cmd_index)

    p_run = sub.add_parser("run", help="Run the multi-step pipeline")
    p_run.add_argument("--data", help="Path to data file (CSV or Excel)")
    p_run.add_argument("--csv", help="Backward-compatible alias for --data (CSV)")
    p_run.add_argument("--target", default=None, help="Optional target column name (for supervised-ready outputs)")
    p_run.add_argument("--no-preprocess", action="store_true", help="Disable preprocessing engine (no cleaned dataset export)")
    p_run.add_argument("--query", required=True, help="User request / analysis prompt")
    p_run.set_defaults(func=cmd_run)

    return p

def main():
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)

if __name__ == "__main__":
    main()
