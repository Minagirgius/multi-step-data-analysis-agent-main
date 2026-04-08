import os
import math
from typing import List, Dict, Any, Optional
import pandas as pd
import numpy as np

from src.config import CHARTS_DIR, ensure_dirs
from src.orchestrator.schemas import EDAResult, ChartSpec
from src.tools.charting import make_charts

def run_eda(csv_path: str, chart_plan: List[ChartSpec]) -> EDAResult:
    ensure_dirs()
    from src.tools.data_loader import read_table
    df = read_table(csv_path)

    # Basic types
    dtypes = {c: str(t) for c, t in df.dtypes.items()}
    missing = {c: int(df[c].isna().sum()) for c in df.columns}

    # Numeric summary
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    numeric_summary: Dict[str, Dict[str, float]] = {}
    for c in numeric_cols:
        s = df[c].dropna()
        if s.empty:
            continue
        numeric_summary[c] = {
            "count": float(s.count()),
            "mean": float(s.mean()),
            "std": float(s.std(ddof=1)) if s.count() > 1 else 0.0,
            "min": float(s.min()),
            "p25": float(s.quantile(0.25)),
            "median": float(s.median()),
            "p75": float(s.quantile(0.75)),
            "max": float(s.max()),
        }

    # Categorical top values
    categorical_top: Dict[str, List[Dict[str, Any]]] = {}
    cat_cols = [c for c in df.columns if c not in numeric_cols]
    for c in cat_cols[:8]:  # cap to keep output small
        vc = df[c].astype(str).value_counts(dropna=False).head(5)
        categorical_top[c] = [{"value": idx, "count": int(v)} for idx, v in vc.items()]

    # Correlations
    correlations = None
    if len(numeric_cols) >= 2:
        corr = df[numeric_cols].corr(numeric_only=True)
        correlations = {r: {c: float(corr.loc[r, c]) for c in corr.columns} for r in corr.index}

    chart_paths = make_charts(df, chart_plan, out_dir=CHARTS_DIR)

    return EDAResult(
        dataset_path=csv_path,
        shape=[int(df.shape[0]), int(df.shape[1])],
        dtypes=dtypes,
        missing=missing,
        numeric_summary=numeric_summary,
        categorical_top=categorical_top,
        correlations=correlations,
        chart_paths=chart_paths
    )
