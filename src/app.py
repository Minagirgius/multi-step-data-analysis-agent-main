import sys
from pathlib import Path
# Ensure project root is on PYTHONPATH when running `streamlit run src/app.py`
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import os
import json
import time
from datetime import datetime
import pandas as pd
import streamlit as st

from src.tools.pdf_rag import build_or_load_index
from src.orchestrator.runner import run_pipeline
from src.config import DOCS_DIR, CSV_DIR

st.set_page_config(page_title="Multi-Step Data Analysis Agent", layout="wide")

st.title("📌 Multi-Step Data Analysis Agent (EDA + RAG + Automation)")
st.caption("Upload a dataset + lecture PDFs, ask a question, then run: EDA → RAG → (optional LLM) → Preprocessing (optional) → Report/Dashboard/Email.")

# ---------- Helpers ----------
def _safe_name(name: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in name)

def _save_upload(uploaded_file, dest_dir: str) -> str:
    os.makedirs(dest_dir, exist_ok=True)
    out_path = os.path.join(dest_dir, _safe_name(uploaded_file.name))
    with open(out_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    return out_path

def _read_bytes(p: str) -> bytes:
    with open(p, "rb") as f:
        return f.read()

# ---------- Sidebar: Run settings ----------
with st.sidebar:
    st.header("Run settings")

    analysis_mode = st.selectbox("Analysis mode", ["rules", "ollama"], index=1, key="sb_mode")
    ollama_model = st.text_input("Ollama model", value=os.getenv("OLLAMA_MODEL", "llama3.1"), key="sb_ollama_model")
    rebuild_index = st.checkbox("Rebuild RAG index", value=False, key="sb_rebuild")

    st.divider()
    export_cleaned = st.checkbox("Export cleaned dataset (ML/Data Mining ready)", value=True, key="sb_export_cleaned")
    export_readable = st.checkbox("Export human-readable cleaned dataset", value=True, key="sb_export_readable")
    target_col = st.text_input("Target column (optional)", value="", key="sb_target") if export_cleaned else ""

    st.divider()
    st.caption("Folders")
    st.code(f"PDFs: {DOCS_DIR}\nData: {CSV_DIR}")

# set env vars for LLM mode
os.environ["ANALYSIS_MODE"] = analysis_mode
if analysis_mode == "ollama":
    os.environ["OLLAMA_HOST"] = os.getenv("OLLAMA_HOST", "http://localhost:11434")
    os.environ["OLLAMA_MODEL"] = ollama_model

# ---------- Main layout ----------
col_left, col_right = st.columns(2, gap="large")

with col_left:
    st.subheader("1) Upload dataset")
    dataset_file = st.file_uploader("Dataset (.csv/.xlsx)", type=["csv", "xlsx", "xls"], key="upl_dataset")
    dataset_path = None
    if dataset_file is not None:
        dataset_path = _save_upload(dataset_file, CSV_DIR)
        st.success(f"Saved: {os.path.basename(dataset_path)}")
        # preview
        try:
            if dataset_path.lower().endswith(".csv"):
                df_preview = pd.read_csv(dataset_path).head(15)
            else:
                df_preview = pd.read_excel(dataset_path).head(15)
            st.dataframe(df_preview, use_container_width=True)
        except Exception as e:
            st.warning(f"Preview not available: {type(e).__name__}")

with col_right:
    st.subheader("2) Upload lecture PDFs")
    pdf_files = st.file_uploader("Lecture PDFs (.pdf)", type=["pdf"], accept_multiple_files=True, key="upl_pdfs")
    if pdf_files:
        saved = []
        for p in pdf_files:
            saved.append(_save_upload(p, DOCS_DIR))
        st.success(f"Saved {len(saved)} PDF(s)")

    build_col1, build_col2 = st.columns([1, 1])
    with build_col1:
        if st.button("Build/Load RAG Index", key="btn_build_index"):
            with st.spinner("Building/loading index..."):
                vs = build_or_load_index(force_rebuild=rebuild_index)
            st.success("Index ready ✅" if vs else "No PDFs found — add PDFs to data/docs")

st.subheader("3) Ask a question")
query = st.text_input("Query", value="Run EDA and cite lecture snippets", key="inp_query")

run_btn = st.button("🚀 Run pipeline", type="primary", key="btn_run")

if run_btn:
    if not dataset_path:
        st.error("Please upload a dataset first.")
    else:
        t0 = time.time()
        with st.spinner("Running pipeline..."):
            artifacts = run_pipeline(
                user_query=query,
                data_path=dataset_path,
                target=(target_col.strip() or None),
                do_preprocess=export_cleaned
            )
        dt = time.time() - t0
        st.success(f"Done in {dt:.1f}s ✅")

        # ---------- Outputs ----------
        out_left, out_right = st.columns(2, gap="large")

        with out_left:
            st.subheader("📄 Latest Report (PDF)")
            st.write(os.path.basename(artifacts.report_path))
            st.download_button(
                "Download report.pdf",
                data=_read_bytes(artifacts.report_path),
                file_name=os.path.basename(artifacts.report_path),
                mime="application/pdf",
                key="dl_report"
            )

            st.subheader("✉️ Latest Email Draft")
            try:
                email_txt = _read_bytes(artifacts.email_draft_path).decode("utf-8", errors="ignore")
                st.code(email_txt, language="text")
                st.download_button(
                    "Download email.txt",
                    data=_read_bytes(artifacts.email_draft_path),
                    file_name=os.path.basename(artifacts.email_draft_path),
                    mime="text/plain",
                    key="dl_email"
                )
            except Exception:
                st.info("Email draft file generated, but could not be previewed.")

            # Cleaned dataset section
            if export_cleaned and artifacts.cleaned_dataset_path:
                st.subheader("🧼 Cleaned dataset (ML-ready)")
                st.write(os.path.basename(artifacts.cleaned_dataset_path))
                st.download_button(
                    "Download cleaned_data.csv",
                    data=_read_bytes(artifacts.cleaned_dataset_path),
                    file_name=os.path.basename(artifacts.cleaned_dataset_path),
                    mime="text/csv",
                    key="dl_cleaned"
                )
                if artifacts.preprocess_pipeline_path:
                    st.download_button(
                        "Download preprocessing_decisions.json",
                        data=_read_bytes(artifacts.preprocess_pipeline_path),
                        file_name=os.path.basename(artifacts.preprocess_pipeline_path),
                        mime="application/json",
                        key="dl_preproc"
                    )

            # Human-readable cleaned dataset section
            if export_readable and getattr(artifacts, "readable_dataset_path", None):
                st.subheader("📄 Cleaned dataset (human-readable)")
                st.write(os.path.basename(artifacts.readable_dataset_path))
                st.download_button(
                    "Download cleaned_readable.csv",
                    data=_read_bytes(artifacts.readable_dataset_path),
                    file_name=os.path.basename(artifacts.readable_dataset_path),
                    mime="text/csv",
                    key="dl_readable"
                )

        with out_right:
            st.subheader("📊 Dashboard (latest rows)")
            try:
                dash_df = pd.read_csv(artifacts.dashboard_path).tail(8)
                st.dataframe(dash_df, use_container_width=True)
                st.download_button(
                    "Download dashboard.csv",
                    data=_read_bytes(artifacts.dashboard_path),
                    file_name=os.path.basename(artifacts.dashboard_path),
                    mime="text/csv",
                    key="dl_dash"
                )
            except Exception:
                st.info("Dashboard file generated, but could not be displayed.")

            st.subheader("🧾 Run log")
            try:
                runlog = json.loads(_read_bytes(artifacts.run_log_path).decode("utf-8", errors="ignore"))
                st.json(runlog)
                st.download_button(
                    "Download run_log.json",
                    data=_read_bytes(artifacts.run_log_path),
                    file_name=os.path.basename(artifacts.run_log_path),
                    mime="application/json",
                    key="dl_runlog"
                )
            except Exception:
                st.info("Run log generated, but could not be displayed.")

        # ---------- Charts (from run log) ----------
        try:
            runlog = json.loads(_read_bytes(artifacts.run_log_path).decode("utf-8", errors="ignore"))
            chart_paths = (runlog.get("eda") or {}).get("chart_paths") or []
            if chart_paths:
                st.subheader("📈 Charts")
                for i, p in enumerate(chart_paths):
                    if p and os.path.exists(p):
                        st.image(p, caption=os.path.basename(p), use_container_width=True)
        except Exception:
            pass
