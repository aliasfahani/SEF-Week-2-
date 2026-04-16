from typing import Dict

from fastapi import FastAPI
from fastapi.responses import JSONResponse

from app.config import ARTIFACTS_DIR, PROMPTS_DIR, get_settings
from app.llm_chain import LLMChain
from app.predictor import PricePredictor
from app.schemas import QueryRequest, ResponsePayload
from app.stats import load_training_stats


app = FastAPI(title="AI Real Estate Agent", version="1.0.0")

settings = get_settings()
predictor = PricePredictor(ARTIFACTS_DIR)
training_stats = load_training_stats(ARTIFACTS_DIR)
llm_chain = LLMChain(
    api_key=settings.gemini_api_key,
    model_name=settings.gemini_model_name,
    prompts_dir=PROMPTS_DIR,
    artifacts_dir=ARTIFACTS_DIR,
)


def merge_features(extracted: Dict[str, object], overrides: Dict[str, object]) -> Dict[str, object]:
    merged = extracted.copy()
    for key, value in overrides.items():
        if value is not None and value != "":
            merged[key] = value
    return merged


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/predict", response_model=ResponsePayload)
def predict_price(request: QueryRequest):
    try:
        extraction = llm_chain.extract_features(request.query)
        extracted_dict = extraction.features.model_dump()
        overrides_dict = (
            request.user_overrides.model_dump() if request.user_overrides is not None else {}
        )
        merged = merge_features(extracted_dict, overrides_dict)
        missing = predictor.missing_features(merged)

        extraction.metadata.missing_required = missing
        extraction.metadata.validation_passed = len(missing) == 0

        if missing:
            return ResponsePayload(
                status="needs_review",
                query=request.query,
                extracted=extraction,
                merged_features=merged,
                prediction=None,
                interpretation=None,
                training_stats=None,
                errors=["Missing required features. Please fill them before prediction."],
            )

        prediction = predictor.predict(merged)
        interpretation = llm_chain.interpret_prediction(
            query=request.query,
            merged_features=merged,
            prediction=prediction,
            training_stats=training_stats,
        )

        return ResponsePayload(
            status="predicted",
            query=request.query,
            extracted=extraction,
            merged_features=merged,
            prediction=prediction,
            interpretation=interpretation,
            training_stats={
                "median_sale_price": training_stats["median_sale_price"],
                "q1_sale_price": training_stats["q1_sale_price"],
                "q3_sale_price": training_stats["q3_sale_price"],
            },
            errors=[],
        )
    except Exception as exc:
        fallback_extraction = llm_chain.extract_features(request.query, version="v1")
        payload = ResponsePayload(
            status="fallback",
            query=request.query,
            extracted=fallback_extraction,
            merged_features={},
            prediction=None,
            interpretation="Fallback response returned due to internal error.",
            training_stats=None,
            errors=[str(exc)],
        )
        return JSONResponse(status_code=500, content=payload.model_dump())
