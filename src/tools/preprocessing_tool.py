import os
import json
from dataclasses import dataclass
from typing import Optional, Dict, Any, List, Tuple

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer

from src.tools.data_loader import dataset_name

@dataclass
class PreprocessArtifacts:
    cleaned_x_path: str
    cleaned_xy_path: str
    readable_cleaned_path: str
    y_path: Optional[str]
    y_mapping_path: Optional[str]
    pipeline_json_path: str

def _detect_datetime_cols(df: pd.DataFrame, sample: int = 200, min_parse_rate: float = 0.8) -> List[str]:
    dt_cols = []
    for c in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[c]):
            dt_cols.append(c)
            continue
        if df[c].dtype == object:
            s = df[c].dropna().astype(str)
            if s.empty:
                continue
            s = s.head(sample)
            parsed = pd.to_datetime(s, errors="coerce", utc=False)
            rate = parsed.notna().mean()
            # avoid treating low-info ids as dates; still ok for generic engine
            if rate >= min_parse_rate:
                dt_cols.append(c)
    return dt_cols

def _make_datetime_features(df: pd.DataFrame, col: str) -> pd.DataFrame:
    d = pd.to_datetime(df[col], errors="coerce")
    out = pd.DataFrame(index=df.index)
    out[f"{col}__year"] = d.dt.year
    out[f"{col}__month"] = d.dt.month
    out[f"{col}__day"] = d.dt.day
    out[f"{col}__dayofweek"] = d.dt.dayofweek
    return out

def _cap_outliers(df: pd.DataFrame, numeric_cols: List[str], q_low: float, q_high: float) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    caps = {}
    out = df.copy()
    for c in numeric_cols:
        s = out[c]
        if s.dropna().empty:
            continue
        lo = float(s.quantile(q_low))
        hi = float(s.quantile(q_high))
        out[c] = s.clip(lo, hi)
        caps[c] = {"q_low": q_low, "q_high": q_high, "low": lo, "high": hi}
    return out, caps

def run_preprocessing(
    df: pd.DataFrame,
    out_dir: str,
    input_path: str,
    target: Optional[str] = None,
    max_drop_missing: float = 0.95,
    max_onehot_cardinality: int = 30,
    cap_outliers: bool = True,
    cap_q_low: float = 0.01,
    cap_q_high: float = 0.99,
) -> Tuple[PreprocessArtifacts, Dict[str, Any]]:
    """Preprocessing engine:
    - drops all-null / constant columns
    - optional outlier capping on numeric
    - imputes missing (median/mode)
    - scales numeric
    - one-hot encodes categoricals (drops high-cardinality categoricals by default)
    - extracts datetime features
    Saves:
    - cleaned_X.csv (features)
    - cleaned_Xy.csv (features + target if provided)
    - y.csv (+ mapping if encoded)
    - preprocess_*.json (decision log)
    """
    os.makedirs(out_dir, exist_ok=True)
    name = dataset_name(input_path)

    decisions: Dict[str, Any] = {
        "input": os.path.basename(input_path),
        "target": target,
        "policy": {
            "max_drop_missing": max_drop_missing,
            "max_onehot_cardinality": max_onehot_cardinality,
            "cap_outliers": cap_outliers,
            "cap_quantiles": [cap_q_low, cap_q_high],
        },
        "drops": {},
        "datetime_features": {},
        "outlier_caps": {},
        "transformers": {},
    }

    df0 = df.copy()
    before_shape = [int(df0.shape[0]), int(df0.shape[1])]
    before_missing_total = int(df0.isna().sum().sum())

    # Separate target
    y = None
    if target and target in df0.columns:
        y = df0[target].copy()
        X = df0.drop(columns=[target])
    else:
        X = df0.copy()

    # Drop all-null columns
    all_null = [c for c in X.columns if X[c].isna().all()]
    if all_null:
        X = X.drop(columns=all_null)
    decisions["drops"]["all_null_columns"] = all_null

    # Drop constant columns
    constant = []
    for c in X.columns:
        s = X[c].dropna()
        if not s.empty and s.nunique(dropna=True) <= 1:
            constant.append(c)
    if constant:
        X = X.drop(columns=constant)
    decisions["drops"]["constant_columns"] = constant

    # Drop columns with extreme missingness
    miss_ratio = X.isna().mean()
    high_missing = miss_ratio[miss_ratio > max_drop_missing].index.tolist()
    if high_missing:
        X = X.drop(columns=high_missing)
    decisions["drops"]["high_missing_columns"] = high_missing

    # Datetime detection & feature extraction
    dt_cols = _detect_datetime_cols(X)
    dt_features = []
    for c in dt_cols:
        feats = _make_datetime_features(X, c)
        # add and drop original
        X = pd.concat([X.drop(columns=[c]), feats], axis=1)
        dt_features.extend(list(feats.columns))
        decisions["datetime_features"][c] = list(feats.columns)

    # Type detection
    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = [c for c in X.columns if c not in numeric_cols]

    # Handle booleans as categoricals
    bool_cols = [c for c in X.columns if X[c].dtype == bool]
    for c in bool_cols:
        if c in numeric_cols:
            numeric_cols.remove(c)
        if c not in cat_cols:
            cat_cols.append(c)

    # High-cardinality categoricals -> drop (safe default)
    high_card = []
    keep_cat = []
    for c in cat_cols:
        nun = int(X[c].astype(str).nunique(dropna=True))
        if nun > max_onehot_cardinality:
            high_card.append(c)
        else:
            keep_cat.append(c)
    if high_card:
        X = X.drop(columns=high_card)
    decisions["drops"]["high_cardinality_categoricals"] = high_card

    # Recompute cols after drops
    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = [c for c in X.columns if c not in numeric_cols]

    # Optional outlier capping
    if cap_outliers and numeric_cols:
        X, caps = _cap_outliers(X, numeric_cols, cap_q_low, cap_q_high)
        decisions["outlier_caps"] = caps

    # Human-readable cleaned dataset (no scaling/encoding)
    readable = X.copy()
    readable_impute = {"numeric": {}, "categorical": {}}

    # Impute numeric with median
    for c in numeric_cols:
        s = pd.to_numeric(readable[c], errors="coerce")
        med = float(s.median()) if not s.dropna().empty else 0.0
        readable[c] = s.fillna(med)
        readable_impute["numeric"][c] = med

    # Impute categoricals with mode
    for c in cat_cols:
        s = readable[c]
        mode_s = s.mode(dropna=True)
        fill = mode_s.iloc[0] if not mode_s.empty else "NA"
        readable[c] = s.fillna(fill)
        readable_impute["categorical"][c] = str(fill)

    # Keep target in readable output if provided (no encoding; impute if missing)
    if y is not None and target:
        y_read = y.copy()
        if pd.api.types.is_numeric_dtype(y_read):
            ys = pd.to_numeric(y_read, errors="coerce")
            med = float(ys.median()) if not ys.dropna().empty else 0.0
            y_read = ys.fillna(med)
            readable_impute["target"] = med
        else:
            mode_s = y_read.mode(dropna=True)
            fill = mode_s.iloc[0] if not mode_s.empty else "NA"
            y_read = y_read.fillna(fill)
            readable_impute["target"] = str(fill)
        readable[target] = y_read.values

    readable_cleaned_path = os.path.join(out_dir, f"cleaned_readable_{name}.csv")
    readable.to_csv(readable_cleaned_path, index=False)
    decisions["readable_imputation"] = {"strategy": "median/mode", "values": readable_impute}

    # Build sklearn preprocessing
    numeric_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    pre = ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, numeric_cols),
            ("cat", cat_pipe, cat_cols),
        ],
        remainder="drop"
    )
    pipe = Pipeline(steps=[("preprocess", pre)])

    decisions["transformers"]["numeric_cols"] = numeric_cols
    decisions["transformers"]["categorical_cols"] = cat_cols
    decisions["transformers"]["numeric_imputer"] = "median"
    decisions["transformers"]["categorical_imputer"] = "most_frequent"
    decisions["transformers"]["scaler"] = "StandardScaler"
    decisions["transformers"]["encoder"] = "OneHotEncoder(handle_unknown=ignore)"

    # Fit/transform
    Xt = pipe.fit_transform(X)

    # Feature names extraction (best effort)
    try:
        pre2 = pipe.named_steps["preprocess"]
        num_cols = list(pre2.transformers_[0][2])
        cat_cols2 = list(pre2.transformers_[1][2])
        ohe = pre2.named_transformers_["cat"].named_steps["onehot"]
        cat_names = ohe.get_feature_names_out(cat_cols2).tolist()
        feat_names = num_cols + cat_names
    except Exception:
        feat_names = [f"f{i}" for i in range(Xt.shape[1])]

    cleaned_X = pd.DataFrame(Xt, columns=feat_names)

    # Target handling
    y_path = None
    y_mapping_path = None
    if y is not None:
        # Encode target if non-numeric for ML readiness
        y_series = y
        if not pd.api.types.is_numeric_dtype(y_series):
            le = LabelEncoder()
            y_enc = le.fit_transform(y_series.astype(str).fillna("NA"))
            mapping = {cls: int(i) for i, cls in enumerate(le.classes_)}
            y_series = pd.Series(y_enc, name=target, index=df0.index)
            y_mapping_path = os.path.join(out_dir, f"target_mapping_{name}.json")
            with open(y_mapping_path, "w", encoding="utf-8") as f:
                json.dump(mapping, f, ensure_ascii=False, indent=2)
            decisions["target_encoding"] = {"type": "LabelEncoder", "mapping_file": os.path.basename(y_mapping_path)}
        else:
            decisions["target_encoding"] = {"type": "none"}

        y_path = os.path.join(out_dir, f"y_{name}.csv")
        y_series.to_csv(y_path, index=False)

        cleaned_Xy = cleaned_X.copy()
        cleaned_Xy[target] = y_series.values
    else:
        cleaned_Xy = cleaned_X.copy()

    cleaned_x_path = os.path.join(out_dir, f"cleaned_X_{name}.csv")
    cleaned_xy_path = os.path.join(out_dir, f"cleaned_Xy_{name}.csv")

    cleaned_X.to_csv(cleaned_x_path, index=False)
    cleaned_Xy.to_csv(cleaned_xy_path, index=False)

    # Write decision log
    after_shape = [int(cleaned_Xy.shape[0]), int(cleaned_Xy.shape[1])]
    decisions["before"] = {"shape": before_shape, "missing_total": before_missing_total}
    decisions["after"] = {"shape": after_shape, "notes": "After preprocessing, features are numeric-ready for ML/data mining."}
    decisions["outputs"] = {
        "cleaned_x": os.path.basename(cleaned_x_path),
        "cleaned_xy": os.path.basename(cleaned_xy_path),
        "y": os.path.basename(y_path) if y_path else None,
        "target_mapping": os.path.basename(y_mapping_path) if y_mapping_path else None,
        "readable_cleaned": os.path.basename(readable_cleaned_path) if readable_cleaned_path else None,
    }

    pipeline_json_path = os.path.join(out_dir, f"preprocess_{name}.json")
    with open(pipeline_json_path, "w", encoding="utf-8") as f:
        json.dump(decisions, f, ensure_ascii=False, indent=2)

    artifacts = PreprocessArtifacts(
        cleaned_x_path=cleaned_x_path,
        cleaned_xy_path=cleaned_xy_path,
        readable_cleaned_path=readable_cleaned_path,
        y_path=y_path,
        y_mapping_path=y_mapping_path,
        pipeline_json_path=pipeline_json_path
    )
    return artifacts, decisions
