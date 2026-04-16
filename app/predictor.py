import json
from pathlib import Path
from typing import Dict, List

import joblib
import pandas as pd


class PricePredictor:
    def __init__(self, artifacts_dir: Path) -> None:
        self.artifacts_dir = artifacts_dir
        self.model = joblib.load(artifacts_dir / "model.joblib")
        with open(artifacts_dir / "feature_config.json", "r", encoding="utf-8") as f:
            self.feature_config = json.load(f)

    @property
    def required_features(self) -> List[str]:
        return self.feature_config["required_features"]

    def missing_features(self, feature_payload: Dict[str, object]) -> List[str]:
        missing = []
        for feature in self.required_features:
            value = feature_payload.get(feature)
            if value is None or value == "":
                missing.append(feature)
        return missing

    def predict(self, feature_payload: Dict[str, object]) -> float:
        ordered_values = {feature: feature_payload.get(feature) for feature in self.required_features}
        inference_df = pd.DataFrame([ordered_values])
        prediction = self.model.predict(inference_df)[0]
        return float(prediction)
