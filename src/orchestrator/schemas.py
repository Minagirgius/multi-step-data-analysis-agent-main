from pydantic import BaseModel, Field
from typing import List, Dict, Optional, Any

class Citation(BaseModel):
    source: str
    page: int
    snippet: str

class ChartSpec(BaseModel):
    kind: str  # 'hist', 'bar', 'line', 'corr'
    x: Optional[str] = None
    y: Optional[str] = None
    groupby: Optional[str] = None
    title: Optional[str] = None

class Plan(BaseModel):
    steps: List[str] = Field(default_factory=list)
    chart_plan: List[ChartSpec] = Field(default_factory=list)
    retrieve_query: str = ""

class EDAResult(BaseModel):
    dataset_path: str
    shape: List[int]
    dtypes: Dict[str, str]
    missing: Dict[str, int]
    numeric_summary: Dict[str, Dict[str, float]]
    categorical_top: Dict[str, List[Dict[str, Any]]]
    correlations: Optional[Dict[str, Dict[str, float]]] = None
    chart_paths: List[str] = Field(default_factory=list)


class PreprocessResult(BaseModel):
    input_path: str
    target: Optional[str] = None
    cleaned_x_path: str
    cleaned_xy_path: str
    readable_cleaned_path: str
    y_path: Optional[str] = None
    y_mapping_path: Optional[str] = None
    pipeline_json_path: str
    decisions: Dict[str, Any] = Field(default_factory=dict)

class AnalysisResult(BaseModel):
    executive_summary: str
    key_findings: List[str]
    cleaning_recommendations: List[str]
    lecture_support: List[Citation] = Field(default_factory=list)
    external_context: Dict[str, Any] = Field(default_factory=dict)
    limitations: List[str] = Field(default_factory=list)

class Artifacts(BaseModel):
    report_path: str
    dashboard_path: str
    email_draft_path: str
    run_log_path: str
    cleaned_dataset_path: Optional[str] = None
    preprocess_pipeline_path: Optional[str] = None
    readable_dataset_path: Optional[str] = None
