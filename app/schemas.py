from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, Field


class PropertyFeatures(BaseModel):
    GrLivArea: Optional[float] = None
    LotArea: Optional[float] = None
    OverallQual: Optional[int] = None
    OverallCond: Optional[int] = None
    YearBuilt: Optional[int] = None
    GarageCars: Optional[float] = None
    TotalBsmtSF: Optional[float] = None
    FullBath: Optional[float] = None
    BedroomAbvGr: Optional[float] = None
    LotFrontage: Optional[float] = None
    Neighborhood: Optional[str] = None
    ExterQual: Optional[str] = None


class ExtractionMetadata(BaseModel):
    confidently_extracted: List[str] = Field(default_factory=list)
    missing_required: List[str] = Field(default_factory=list)
    extraction_notes: str = ""
    prompt_version: str = "v1"
    validation_passed: bool = False


class Stage1Extraction(BaseModel):
    features: PropertyFeatures
    metadata: ExtractionMetadata


class QueryRequest(BaseModel):
    query: str = Field(min_length=3)
    user_overrides: Optional[PropertyFeatures] = None


class ResponsePayload(BaseModel):
    status: Literal["needs_review", "predicted", "fallback"]
    query: str
    extracted: Stage1Extraction
    merged_features: Dict[str, object]
    prediction: Optional[float] = None
    interpretation: Optional[str] = None
    training_stats: Optional[Dict[str, float]] = None
    errors: List[str] = Field(default_factory=list)
