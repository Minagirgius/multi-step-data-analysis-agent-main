# Final Project — Data Analysis Report Agent (PDF Lectures RAG + CSV EDA + External API)

A **multi-step AI Agent system** that turns a CSV dataset into a decision-ready report, **grounded in PDF lecture notes with citations**.

## What it does (end-to-end)
1. **CSV EDA (real computation):** stats, missing values, correlations + charts.
2. **PDF RAG (grounding):** retrieves relevant lecture snippets and attaches **file/page citations**.
3. **External API context (multi-source):** fetches small context from a public API (**WorldTimeAPI**) to demonstrate multi-source retrieval.
4. **Agent orchestration:** planner → tools → analyzer → actions.
5. **Automated actions:** generates:
   - **PDF report**
   - **dashboard.csv** update
   - **email draft**
6. **Evaluation harness:** runs test cases and checks artifacts + run logs.

> Works out-of-the-box in **offline-friendly rules mode** (no keys required).  
> LLM integration is **pluggable** via `ANALYSIS_MODE=llm` and `src/llm/llm_interface.py`.

---

## Architecture (high level)

```
User Query + CSV
      |
      v
[Planner] -> steps + chart plan
      |
      v
[Tools]
  - CSV EDA (pandas) -> EDAResult + charts
  - PDF RAG (FAISS)  -> citations (source/page/snippet)
  - External API     -> external_context
      |
      v
[Analyst]
  - Produces structured AnalysisResult (Pydantic)
  - **Groundedness rule:** lecture-based claims only if citations exist
      |
      v
[Actions]
  - report.pdf (includes charts + citations + external context)
  - dashboard.csv append
  - email draft
      |
      v
[Observability]
  - run_log.json includes plan, outputs, and **timings per step**
```

---

## Folder layout

- `data/docs/` — put your **PDF lectures** here
- `data/csv/` — put your **datasets** here
- `data/outputs/` — generated reports/charts/logs
- `src/` — orchestrator + tools + evaluation

---

## Quickstart

### 1) Install
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
source .venv/bin/activate
pip install -r requirements.txt
```

### 2) Put inputs
- Add PDFs to: `data/docs/`
- Add CSV to: `data/csv/`

### 3) Build the PDF index (RAG)
```bash
python -m src.main index
```

### 4) Run a report (CLI)
```bash
python -m src.main run --csv data/csv/sample_sales.csv --query "Analyze this dataset and give top insights and cleaning recommendations"
```

Outputs:
- Report PDF: `data/outputs/reports/...pdf`
- Charts: `data/outputs/charts/...png`
- Dashboard: `data/outputs/dashboard.csv`
- Email draft: `data/outputs/email_drafts/...txt`
- Run log (with timings): `data/outputs/runs/...json`

---

## Streamlit UI (optional)
```bash
streamlit run src/app.py
```

---

## Evaluation
Edit `eval/test_cases.json`, then run:
```bash
python -m src.eval.run_eval --cases eval/test_cases.json
```

The eval output (`eval/results.json`) includes:
- artifact creation success
- presence of external context
- presence of timing traces (observability)

---

## Groundedness (anti-hallucination)
- The agent **only** references lecture methodology when retrieval returns **citations**.
- If no citations are found, the report explicitly states that **no lecture support** was available.

---

## External API note
The project uses **WorldTimeAPI** for a simple no-key external call. If unavailable, it falls back safely and records the failure note in the report/run log.

---

## Demo checklist (for your final video)
1. Run `index` (show PDF RAG indexing)
2. Run `run` (show multi-step pipeline)
3. Open the generated PDF report (charts + citations)
4. Show dashboard.csv updated + email draft
5. Run evaluation (`run_eval`) and show results



---

## Using a real LLM (recommended for passing/demo)

Default is **rules mode** (no keys). To use a real model locally, use **Ollama**.

### 1) Install Ollama
Install Ollama for Windows/macOS/Linux.

### 2) Pull a model
```bash
ollama pull llama3.1
```

### 3) Set environment variables
Copy `.env.example` to `.env` and set:
```env
ANALYSIS_MODE=ollama
OLLAMA_HOST=http://localhost:11434
OLLAMA_MODEL=llama3.1
```

### 4) Run as usual
```bash
python -m src.main index
python -m src.main run --csv data/csv/sample_sales.csv --query "Analyze and cite lecture snippets"
```

If the LLM output is not valid JSON, the system safely falls back to rules.


---

## Preprocessing Engine (NEW)

The pipeline now exports a **cleaned dataset** that is ready for ML / data mining:

Outputs in `data/outputs/processed/`:
- `cleaned_X_<dataset>.csv`  (features only)
- `cleaned_Xy_<dataset>.csv` (features + target if provided)
- `y_<dataset>.csv`          (encoded target if non-numeric)
- `target_mapping_<dataset>.json` (if target was label-encoded)
- `preprocess_<dataset>.json` (full decision log: drops, policies, outlier caps, datetime features)

### Run with a target column (optional)
```bash
python -m src.main run --data data/csv/diamonds.csv --target price --query "Prepare cleaned dataset for ML and explain preprocessing with citations if available"
```

If you don't provide `--target`, the engine still produces `cleaned_X` and `cleaned_Xy` (same file, no y column).



### Human-readable cleaned dataset (NEW)
The preprocessing engine also exports a **human-friendly** cleaned CSV (no scaling/one-hot) at:
- `data/outputs/processed/cleaned_readable_<dataset>.csv`

Use this when you want a cleaned dataset you can understand and inspect, while `cleaned_X/cleaned_Xy` remain ML-ready.
