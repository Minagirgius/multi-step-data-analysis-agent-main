import os
from datetime import datetime
from typing import List

from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
from reportlab.lib.units import inch
from reportlab.lib.utils import ImageReader

from src.config import REPORTS_DIR, ensure_dirs
from src.orchestrator.schemas import EDAResult, AnalysisResult

def build_report_pdf(user_query: str, eda: EDAResult, analysis: AnalysisResult, preprocess=None) -> str:
    ensure_dirs()
    ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    out_path = os.path.join(REPORTS_DIR, f"report_{ts}.pdf")

    c = canvas.Canvas(out_path, pagesize=letter)
    width, height = letter

    def header(title: str):
        c.setFont("Helvetica-Bold", 16)
        c.drawString(1*inch, height - 1*inch, title)
        c.setFont("Helvetica", 10)
        c.drawString(1*inch, height - 1.25*inch, f"Generated: {ts} UTC")

    # Page 1: Summary
    header("Data Analysis Report")
    y = height - 1.6*inch
    c.setFont("Helvetica-Bold", 12)
    c.drawString(1*inch, y, "User Request")
    y -= 0.2*inch
    c.setFont("Helvetica", 10)
    for line in wrap_text(user_query, 95):
        c.drawString(1*inch, y, line)
        y -= 0.16*inch

    y -= 0.15*inch
    c.setFont("Helvetica-Bold", 12)
    c.drawString(1*inch, y, "Executive Summary")
    y -= 0.2*inch
    c.setFont("Helvetica", 10)
    for line in wrap_text(analysis.executive_summary, 95):
        c.drawString(1*inch, y, line)
        y -= 0.16*inch

    y -= 0.15*inch
    c.setFont("Helvetica-Bold", 12)
    c.drawString(1*inch, y, "Key Findings")
    y -= 0.2*inch
    c.setFont("Helvetica", 10)
    for item in analysis.key_findings[:12]:
        for line in wrap_text(f"- {item}", 95):
            c.drawString(1*inch, y, line)
            y -= 0.16*inch
        if y < 1.2*inch:
            c.showPage()
            header("Data Analysis Report (cont.)")
            y = height - 1.6*inch
            c.setFont("Helvetica", 10)

    c.showPage()

    # Page 2: Dataset profile
    header("Dataset Profile")
    y = height - 1.6*inch
    c.setFont("Helvetica", 10)
    c.drawString(1*inch, y, f"Dataset: {eda.dataset_path}")
    y -= 0.2*inch
    c.drawString(1*inch, y, f"Shape: {eda.shape[0]} rows x {eda.shape[1]} columns")
    y -= 0.25*inch

    c.setFont("Helvetica-Bold", 11)
    c.drawString(1*inch, y, "Missing Values (top 15)")
    y -= 0.2*inch
    c.setFont("Helvetica", 10)
    miss_sorted = sorted(eda.missing.items(), key=lambda kv: kv[1], reverse=True)[:15]
    for col, cnt in miss_sorted:
        c.drawString(1*inch, y, f"{col}: {cnt}")
        y -= 0.16*inch

    y -= 0.2*inch
    c.setFont("Helvetica-Bold", 11)
    c.drawString(1*inch, y, "Numeric Summary (first 6 numeric cols)")
    y -= 0.2*inch
    c.setFont("Helvetica", 9)
    shown = 0
    for col, stats in eda.numeric_summary.items():
        c.drawString(1*inch, y, f"{col}: mean={stats['mean']:.3f}, min={stats['min']:.3f}, max={stats['max']:.3f}, median={stats['median']:.3f}")
        y -= 0.15*inch
        shown += 1
        if shown >= 6:
            break

    # Preprocessing summary
    header("Preprocessing Engine Output")
    y = height - 1.6*inch
    c.setFont("Helvetica", 10)
    if preprocess is None:
        c.drawString(1*inch, y, "Preprocessing not available.")
    else:
        c.drawString(1*inch, y, f"Input: {preprocess.input_path}")
        y -= 0.2*inch
        c.drawString(1*inch, y, f"Target: {preprocess.target or 'None'}")
        y -= 0.25*inch
        c.setFont("Helvetica-Bold", 11)
        c.drawString(1*inch, y, "Outputs")
        y -= 0.2*inch
        c.setFont("Helvetica", 10)
        outs = [
            f"Cleaned features (X): {preprocess.cleaned_x_path}",
            f"Cleaned dataset (X+y): {preprocess.cleaned_xy_path}",
            f"Human-readable cleaned dataset: {preprocess.readable_cleaned_path}",
            f"Target y: {preprocess.y_path}" if preprocess.y_path else "Target y: None",
            f"Pipeline decisions JSON: {preprocess.pipeline_json_path}",
            f"Target mapping: {preprocess.y_mapping_path}" if preprocess.y_mapping_path else "Target mapping: None",
        ]
        for line in outs:
            for t in wrap_text(line, 95):
                c.drawString(1*inch, y, t)
                y -= 0.16*inch
                if y < 1.2*inch:
                    c.showPage()
                    header("Preprocessing Engine Output (cont.)")
                    y = height - 1.6*inch
                    c.setFont("Helvetica", 10)

        y -= 0.2*inch
        c.setFont("Helvetica-Bold", 11)
        c.drawString(1*inch, y, "Key decisions (summary)")
        y -= 0.2*inch
        c.setFont("Helvetica", 10)
        # summarize drops
        drops = (preprocess.decisions or {}).get("drops", {})
        dtf = (preprocess.decisions or {}).get("datetime_features", {})
        lines = []
        if drops:
            lines.append(f"Dropped columns: " + ", ".join(sorted(set(sum([v for v in drops.values() if isinstance(v, list)], []))))[:300])
        if dtf:
            lines.append(f"Datetime features created from: " + ", ".join(dtf.keys()))
        policy = (preprocess.decisions or {}).get("policy", {})
        if policy:
            lines.append(f"Policy: max_drop_missing={policy.get('max_drop_missing')}, max_onehot_cardinality={policy.get('max_onehot_cardinality')}, cap_outliers={policy.get('cap_outliers')}")
        for line in lines:
            for t in wrap_text(line, 95):
                c.drawString(1*inch, y, t)
                y -= 0.16*inch
                if y < 1.2*inch:
                    c.showPage()
                    header("Preprocessing Engine Output (cont.)")
                    y = height - 1.6*inch
                    c.setFont("Helvetica", 10)

    c.showPage()

    c.showPage()

    # Page 3+: Charts
    if eda.chart_paths:
        header("Charts")
        y = height - 1.6*inch
        for p in eda.chart_paths:
            if not os.path.exists(p):
                continue
            try:
                img = ImageReader(p)
                # fit width
                img_w = width - 2*inch
                img_h = 4.5*inch
                if y - img_h < 1*inch:
                    c.showPage()
                    header("Charts (cont.)")
                    y = height - 1.6*inch
                c.drawImage(img, 1*inch, y - img_h, width=img_w, height=img_h, preserveAspectRatio=True, mask='auto')
                y -= (img_h + 0.4*inch)
            except Exception:
                continue
        c.showPage()

    # External context (API)
    header("External Context (API)")
    y = height - 1.6*inch
    c.setFont("Helvetica", 10)
    if analysis.external_context:
        for k, v in analysis.external_context.items():
            line = f"{k}: {v}"
            for t in wrap_text(line, 95):
                c.drawString(1*inch, y, t)
                y -= 0.16*inch
                if y < 1.2*inch:
                    c.showPage()
                    header("External Context (API) (cont.)")
                    y = height - 1.6*inch
                    c.setFont("Helvetica", 10)
    else:
        c.drawString(1*inch, y, "No external context available.")
    c.showPage()

# Lecture support & sources
    header("Lecture Support (RAG)")
    y = height - 1.6*inch
    c.setFont("Helvetica", 10)
    if not analysis.lecture_support:
        c.drawString(1*inch, y, "No lecture snippets found. Add PDFs to data/docs/ and re-run indexing.")
    else:
        for cit in analysis.lecture_support[:10]:
            block = f"{cit.source} (page {cit.page}): {cit.snippet}"
            for line in wrap_text(block, 95):
                c.drawString(1*inch, y, line)
                y -= 0.16*inch
                if y < 1.2*inch:
                    c.showPage()
                    header("Lecture Support (cont.)")
                    y = height - 1.6*inch
                    c.setFont("Helvetica", 10)

    c.showPage()

    header("Recommendations & Limitations")
    y = height - 1.6*inch
    c.setFont("Helvetica-Bold", 12)
    c.drawString(1*inch, y, "Cleaning Recommendations")
    y -= 0.25*inch
    c.setFont("Helvetica", 10)
    for rec in analysis.cleaning_recommendations[:12]:
        for line in wrap_text(f"- {rec}", 95):
            c.drawString(1*inch, y, line)
            y -= 0.16*inch
        if y < 1.2*inch:
            c.showPage()
            header("Recommendations & Limitations (cont.)")
            y = height - 1.6*inch
            c.setFont("Helvetica", 10)

    y -= 0.2*inch
    c.setFont("Helvetica-Bold", 12)
    c.drawString(1*inch, y, "Limitations")
    y -= 0.25*inch
    c.setFont("Helvetica", 10)
    for lim in analysis.limitations[:10]:
        for line in wrap_text(f"- {lim}", 95):
            c.drawString(1*inch, y, line)
            y -= 0.16*inch
        if y < 1.2*inch:
            c.showPage()
            header("Limitations (cont.)")
            y = height - 1.6*inch
            c.setFont("Helvetica", 10)

    c.save()
    return out_path

def wrap_text(text: str, width: int) -> List[str]:
    # crude wrap for reportlab
    words = (text or "").split()
    lines = []
    cur = []
    cur_len = 0
    for w in words:
        if cur_len + len(w) + (1 if cur else 0) > width:
            lines.append(" ".join(cur))
            cur = [w]
            cur_len = len(w)
        else:
            cur.append(w)
            cur_len += len(w) + (1 if cur_len else 0)
    if cur:
        lines.append(" ".join(cur))
    return lines
