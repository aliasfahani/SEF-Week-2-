import json
import os
from pathlib import Path
import importlib

import requests
try:
    st = importlib.import_module("streamlit")
except ModuleNotFoundError as exc:
    raise ModuleNotFoundError(
        "streamlit is required to run the UI. Install it with: pip install streamlit"
    ) from exc


PROJECT_ROOT = Path(__file__).resolve().parents[1]
FEATURE_CONFIG_PATH = PROJECT_ROOT / "artifacts" / "feature_config.json"
API_URL = os.getenv("API_URL", "http://localhost:8000/predict")


def load_feature_config() -> dict:
    return json.loads(FEATURE_CONFIG_PATH.read_text(encoding="utf-8"))


FEATURE_UI_META = {
    "GrLivArea": {
        "label": "Above-ground living area (sq ft)",
        "help": "Interior living space above ground level, in square feet.",
    },
    "LotArea": {
        "label": "Lot size (sq ft)",
        "help": "Total land area in square feet.",
    },
    "OverallQual": {
        "label": "Overall quality (1-10)",
        "help": "Overall material/finish quality rating (higher is better).",
    },
    "OverallCond": {
        "label": "Overall condition (1-10)",
        "help": "General condition rating (higher is better).",
    },
    "YearBuilt": {
        "label": "Year built",
        "help": "Original construction year of the property.",
    },
    "GarageCars": {
        "label": "Garage capacity (cars)",
        "help": "How many cars fit in the garage.",
    },
    "TotalBsmtSF": {
        "label": "Total basement area (sq ft)",
        "help": "Combined basement area in square feet.",
    },
    "FullBath": {
        "label": "Number of full bathrooms",
        "help": "Bathrooms with toilet, sink, and shower/tub.",
    },
    "BedroomAbvGr": {
        "label": "Number of bedrooms",
        "help": "Bedrooms located above ground level.",
    },
    "LotFrontage": {
        "label": "Lot frontage (ft)",
        "help": "Linear feet of street connected to the property.",
    },
    "Neighborhood": {
        "label": "Neighborhood",
        "help": "Ames neighborhood code (e.g., NAmes, NridgHt, StoneBr).",
    },
    "ExterQual": {
        "label": "Exterior quality",
        "help": "Choose one: None, Po, Fa, TA, Gd, Ex.",
    },
}


def rerun_app() -> None:
    # Streamlit renamed experimental_rerun -> rerun in newer versions.
    if hasattr(st, "rerun"):
        st.rerun()
    elif hasattr(st, "experimental_rerun"):
        st.experimental_rerun()


def render_input_for_feature(feature_name: str, current_value):
    field_meta = FEATURE_UI_META.get(feature_name, {"label": feature_name, "help": ""})
    label = field_meta["label"]
    help_text = field_meta["help"]

    if feature_name in {"Neighborhood", "ExterQual"}:
        default_text = "" if current_value is None else str(current_value)
        return st.text_input(
            label,
            value=default_text,
            help=help_text,
            key=f"input_{feature_name}",
        )
    if feature_name in {"OverallQual", "OverallCond", "YearBuilt"}:
        value = 0 if current_value is None else int(current_value)
        return st.number_input(
            label,
            value=value,
            step=1,
            help=help_text,
            key=f"input_{feature_name}",
        )
    value = 0.0 if current_value is None else float(current_value)
    return st.number_input(
        label,
        value=value,
        step=1.0,
        help=help_text,
        key=f"input_{feature_name}",
    )


st.set_page_config(page_title="AI Real Estate Agent", layout="wide")
st.title("AI Real Estate Agent")
st.caption("Stage 1 extraction -> user review -> ML prediction -> Stage 2 interpretation")

query = st.text_area(
    "Describe a property in plain English",
    placeholder="e.g., 3-bedroom ranch, around 1800 sqft, good exterior quality, in NAmes...",
)

if "last_response" not in st.session_state:
    st.session_state.last_response = None
if "overrides" not in st.session_state:
    st.session_state.overrides = {}

if st.button("Run Stage 1 + Predict"):
    payload = {"query": query, "user_overrides": None}
    try:
        response = requests.post(API_URL, json=payload, timeout=60)
        st.session_state.last_response = response.json()
    except Exception as exc:
        st.error(f"API call failed: {exc}")
        st.stop()

response_payload = st.session_state.last_response
if response_payload:
    status = response_payload.get("status")
    st.subheader("Extraction Output")
    st.json(response_payload.get("extracted", {}))

    if status == "needs_review":
        st.warning("Some required features are missing. Fill them below, then rerun prediction.")
        merged_features = response_payload.get("merged_features", {})
        missing = response_payload.get("extracted", {}).get("metadata", {}).get("missing_required", [])

        st.subheader("Fill Missing Features")
        st.caption("Compact form: complete only the missing items.")
        user_overrides = {}
        n_cols = 2
        cols = st.columns(n_cols)
        for idx, feature in enumerate(missing):
            with cols[idx % n_cols]:
                user_overrides[feature] = render_input_for_feature(feature, merged_features.get(feature))

        if st.button("Submit Missing Features"):
            payload = {"query": response_payload.get("query", query), "user_overrides": user_overrides}
            try:
                follow_up = requests.post(API_URL, json=payload, timeout=60)
                st.session_state.last_response = follow_up.json()
                rerun_app()
            except Exception as exc:
                st.error(f"Follow-up API call failed: {exc}")

    elif status == "predicted":
        st.success("Prediction complete")
        prediction = response_payload.get("prediction")
        interpretation = response_payload.get("interpretation")
        st.metric("Predicted Price", f"${prediction:,.0f}" if prediction is not None else "N/A")
        st.subheader("Interpretation")
        st.write(interpretation)
        st.subheader("Model Context")
        st.json(response_payload.get("training_stats", {}))

    else:
        st.error("Fallback response returned. Check API logs and error payload.")
        st.json(response_payload.get("errors", []))
