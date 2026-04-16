# AI Real Estate Agent (Week 2)

Two-stage LLM prompt chain + supervised ML pipeline for real-estate pricing:

1. Stage 1 (Gemini): extract typed property features from natural language.
2. ML model (scikit-learn pipeline): predict sale price.
3. Stage 2 (Gemini): interpret prediction using training stats context.

## Project Structure

- `notebooks/real_estate_pipeline.py` -> data split, preprocessing, model comparison, artifact export
- `notebooks/prompt_experiment.py` -> Stage-1 prompt versioning experiment (`v1` vs `v2`)
- `app/main.py` -> FastAPI route (`POST /predict`)
- `app/schemas.py` -> Pydantic schemas
- `app/llm_chain.py` -> Gemini Stage 1 + Stage 2 logic with validation/fallbacks
- `ui/streamlit_app.py` -> UI for extraction review and filling missing features
- `artifacts/` -> saved model + stats + prompt logs

## 1) Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Add your Gemini key in `.env`.

## 2) Train and Export Model Artifacts

```bash
python notebooks/real_estate_pipeline.py
```

This generates:
- `artifacts/model.joblib`
- `artifacts/feature_config.json`
- `artifacts/training_stats.json`
- `artifacts/model_comparison.csv`

## 3) Run Prompt Versioning

```bash
python -m notebooks.prompt_experiment
```

This writes:
- `artifacts/prompt_eval_log.jsonl`
- `artifacts/prompt_winner.json`

## 4) Run FastAPI

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

Endpoint:
- `POST /predict`

Example payload:

```json
{
  "query": "3-bed home in NAmes with 1800 sqft and good exterior quality",
  "user_overrides": null
}
```

## 5) Run Streamlit UI

```bash
streamlit run ui/streamlit_app.py
```

The UI:
- shows Stage-1 extracted fields
- highlights missing required features
- lets user fill missing values
- reruns prediction and interpretation

## 6) Docker

Build:

```bash
docker build -t ai-real-estate-agent .
```

Run:

```bash
docker run --env-file .env -p 8000:8000 ai-real-estate-agent
```

API should be reachable at `http://localhost:8000`.

## Failure Case Demonstration

If Gemini returns malformed output or API fails:
- Stage 1 falls back to an empty extraction payload with `validation_passed=false`.
- API returns `status="needs_review"` when required features are missing, or `status="fallback"` on internal failure.
