import time
from contextlib import contextmanager
from typing import Dict, Any

@contextmanager
def timed(step_name: str, timings: Dict[str, float]):
    start = time.perf_counter()
    try:
        yield
    finally:
        timings[step_name] = round((time.perf_counter() - start) * 1000.0, 2)  # ms

def summarize_timings(timings: Dict[str, float]) -> str:
    if not timings:
        return ""
    items = sorted(timings.items(), key=lambda kv: kv[1], reverse=True)
    return ", ".join([f"{k}={v}ms" for k, v in items])
