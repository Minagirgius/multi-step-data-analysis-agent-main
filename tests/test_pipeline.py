import os
from src.orchestrator.runner import run_pipeline

def test_pipeline_runs():
    artifacts = run_pipeline("Test EDA insights and preprocessing", "data/csv/sample_sales.csv", target=None)
    assert os.path.exists(artifacts.report_path)
    assert os.path.exists(artifacts.dashboard_path)
    assert os.path.exists(artifacts.email_draft_path)
    assert os.path.exists(artifacts.run_log_path)
    assert os.path.exists(artifacts.cleaned_dataset_path)
    assert os.path.exists(artifacts.preprocess_pipeline_path)

    assert os.path.exists(artifacts.readable_dataset_path)
