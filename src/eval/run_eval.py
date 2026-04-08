import argparse
import json
from typing import List, Dict, Any
from src.orchestrator.runner import run_pipeline
from src.eval.metrics import artifact_success, runlog_checks

def run_cases(cases: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    results = []
    for i, c in enumerate(cases):
        query = c["query"]
        csv_path = c["csv_path"]
        artifacts = run_pipeline(query, csv_path)

        art_ok = artifact_success(artifacts)
        log_ok = runlog_checks(artifacts.run_log_path)

        res = {
            "case_id": c.get("id", i),
            "query": query,
            "csv_path": csv_path,
            "artifacts": artifacts.model_dump(),
            "artifact_success": art_ok,
            "runlog_checks": log_ok,
        }
        results.append(res)
    return results

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cases", required=True, help="Path to eval test_cases.json")
    p.add_argument("--out", default="eval/results.json", help="Output results json")
    args = p.parse_args()

    with open(args.cases, "r", encoding="utf-8") as f:
        payload = json.load(f)
    cases = payload["cases"]

    results = run_cases(cases)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"results": results}, f, ensure_ascii=False, indent=2)

    # quick summary
    full_artifacts = sum(1 for r in results if all(r["artifact_success"].values()))
    has_api = sum(1 for r in results if r["runlog_checks"].get("has_external_context"))
    has_timings = sum(1 for r in results if r["runlog_checks"].get("has_timings"))
    print(f"Completed {len(results)} cases.")
    print(f"Full artifacts created: {full_artifacts}/{len(results)}")
    print(f"External context captured: {has_api}/{len(results)}")
    print(f"Timing traces captured: {has_timings}/{len(results)}")
    print(f"Saved: {args.out}")

if __name__ == "__main__":
    main()
