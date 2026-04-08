import os
import pandas as pd

SUPPORTED_EXTS = {".csv", ".xlsx", ".xls"}

def read_table(path: str) -> pd.DataFrame:
    """Load CSV or Excel into a DataFrame."""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".csv":
        return pd.read_csv(path)
    if ext in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    raise ValueError(f"Unsupported file type: {ext}. Supported: {sorted(SUPPORTED_EXTS)}")

def dataset_name(path: str) -> str:
    base = os.path.basename(path)
    name = os.path.splitext(base)[0]
    # safe name
    return "".join(ch if ch.isalnum() or ch in "_-" else "_" for ch in name)
