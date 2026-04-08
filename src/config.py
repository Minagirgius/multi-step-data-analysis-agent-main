import os
from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
DOCS_DIR = os.path.join(DATA_DIR, "docs")
CSV_DIR = os.path.join(DATA_DIR, "csv")
OUTPUT_DIR = os.path.join(DATA_DIR, "outputs")

INDEX_DIR = os.path.join(OUTPUT_DIR, "rag_index")
REPORTS_DIR = os.path.join(OUTPUT_DIR, "reports")
CHARTS_DIR = os.path.join(OUTPUT_DIR, "charts")
RUNS_DIR = os.path.join(OUTPUT_DIR, "runs")
EMAIL_DRAFTS_DIR = os.path.join(OUTPUT_DIR, "email_drafts")
PROCESSED_DIR = os.path.join(OUTPUT_DIR, "processed")

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")

def ensure_dirs():
    for d in [OUTPUT_DIR, INDEX_DIR, REPORTS_DIR, CHARTS_DIR, RUNS_DIR, EMAIL_DRAFTS_DIR, PROCESSED_DIR]:
        os.makedirs(d, exist_ok=True)
