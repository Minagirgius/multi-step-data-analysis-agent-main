import os
from typing import List
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from src.orchestrator.schemas import ChartSpec

def make_charts(df: pd.DataFrame, chart_plan: List[ChartSpec], out_dir: str) -> List[str]:
    os.makedirs(out_dir, exist_ok=True)
    paths: List[str] = []

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

    for i, spec in enumerate(chart_plan):
        kind = spec.kind.lower()
        title = spec.title or f"chart_{i}_{kind}"
        safe = "".join(ch if ch.isalnum() or ch in "_-" else "_" for ch in title)[:80]
        path = os.path.join(out_dir, f"{i:02d}_{safe}.png")

        try:
            plt.figure()
            if kind == "hist":
                # plot first numeric col distributions in one figure if many
                for col in numeric_cols[:5]:
                    df[col].dropna().plot(kind="hist", alpha=0.5, bins=20)
                plt.title(title)
                plt.xlabel("Value")
                plt.ylabel("Frequency")

            elif kind == "bar":
                # bar chart for a categorical column top values
                col = spec.x
                if col and col in df.columns:
                    vc = df[col].astype(str).value_counts().head(10)
                    vc.plot(kind="bar")
                    plt.title(title)
                    plt.xlabel(col)
                    plt.ylabel("Count")

            elif kind == "line":
                # requires x and y columns
                x, y = spec.x, spec.y
                if x in df.columns and y in df.columns:
                    d = df[[x, y]].copy()
                    # try parse dates
                    d[x] = pd.to_datetime(d[x], errors="coerce")
                    d = d.dropna()
                    d = d.sort_values(x)
                    d.plot(x=x, y=y, kind="line")
                    plt.title(title)

            elif kind == "corr":
                if len(numeric_cols) >= 2:
                    corr = df[numeric_cols].corr(numeric_only=True)
                    plt.imshow(corr.values)
                    plt.xticks(range(len(numeric_cols)), numeric_cols, rotation=45, ha="right")
                    plt.yticks(range(len(numeric_cols)), numeric_cols)
                    plt.title(title)
                    plt.colorbar()

            else:
                continue

            plt.tight_layout()
            plt.savefig(path, dpi=160)
            paths.append(path)
        except Exception:
            # Skip chart generation failures
            pass
        finally:
            plt.close()

    return paths
