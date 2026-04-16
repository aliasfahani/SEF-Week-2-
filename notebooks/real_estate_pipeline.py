import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler


RANDOM_STATE = 42
TARGET_COL = "SalePrice"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "house-prices-advanced-regression-techniques"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

# 12 model features, including numeric + nominal + ordinal + missing-prone columns.
FEATURES = [
    "GrLivArea",
    "LotArea",
    "OverallQual",
    "OverallCond",
    "YearBuilt",
    "GarageCars",
    "TotalBsmtSF",
    "FullBath",
    "BedroomAbvGr",
    "LotFrontage",
    "Neighborhood",
    "ExterQual",
]

ORDINAL_COLS = ["ExterQual"]
NOMINAL_COLS = ["Neighborhood"]
NUMERIC_COLS = [
    col for col in FEATURES if col not in ORDINAL_COLS and col not in NOMINAL_COLS
]

# Explicit quality ordering for Ames categorical quality features.
QUALITY_ORDER = [["None", "Po", "Fa", "TA", "Gd", "Ex"]]


def load_data() -> pd.DataFrame:
    train_path = DATA_DIR / "train.csv"
    df = pd.read_csv(train_path)
    return df


def build_preprocessor() -> ColumnTransformer:
    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    ordinal_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="None")),
            (
                "encoder",
                OrdinalEncoder(
                    categories=QUALITY_ORDER,
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                ),
            ),
        ]
    )

    nominal_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipe, NUMERIC_COLS),
            ("ordinal", ordinal_pipe, ORDINAL_COLS),
            ("nominal", nominal_pipe, NOMINAL_COLS),
        ]
    )
    return preprocessor


def evaluate_model(model: Pipeline, X: pd.DataFrame, y: pd.Series) -> dict:
    preds = model.predict(X)
    mse = mean_squared_error(y, preds)
    return {
        "mae": float(mean_absolute_error(y, preds)),
        "rmse": float(np.sqrt(mse)),
        "r2": float(r2_score(y, preds)),
    }


def build_candidates(preprocessor: ColumnTransformer) -> dict:
    return {
        "gradient_boosting": Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("model", GradientBoostingRegressor(random_state=RANDOM_STATE)),
            ]
        ),
        "random_forest": Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                (
                    "model",
                    RandomForestRegressor(
                        n_estimators=400,
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
    }


def main() -> None:
    df = load_data()
    X = df[FEATURES].copy()
    y = df[TARGET_COL].copy()

    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=0.40,
        random_state=RANDOM_STATE,
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        random_state=RANDOM_STATE,
    )

    print(f"Train shape: {X_train.shape} | Val shape: {X_val.shape} | Test shape: {X_test.shape}")
    print("Null audit on train split:")
    print(X_train.isnull().sum()[X_train.isnull().sum() > 0].sort_values(ascending=False))

    candidates = build_candidates(build_preprocessor())

    records = []
    best_name = None
    best_model = None
    best_val_mae = float("inf")

    for name, pipeline in candidates.items():
        pipeline.fit(X_train, y_train)
        train_metrics = evaluate_model(pipeline, X_train, y_train)
        val_metrics = evaluate_model(pipeline, X_val, y_val)
        record = {
            "model": name,
            "train_mae": train_metrics["mae"],
            "train_rmse": train_metrics["rmse"],
            "train_r2": train_metrics["r2"],
            "val_mae": val_metrics["mae"],
            "val_rmse": val_metrics["rmse"],
            "val_r2": val_metrics["r2"],
        }
        records.append(record)
        print(f"\n{name} metrics:")
        print(json.dumps(record, indent=2))

        if val_metrics["mae"] < best_val_mae:
            best_val_mae = val_metrics["mae"]
            best_name = name
            best_model = pipeline

    metrics_df = pd.DataFrame(records).sort_values("val_mae")
    metrics_df.to_csv(ARTIFACTS_DIR / "model_comparison.csv", index=False)
    print("\nValidation comparison:")
    print(metrics_df)

    # Final test evaluation is done once on the selected best model.
    test_metrics = evaluate_model(best_model, X_test, y_test)
    print(f"\nSelected model: {best_name}")
    print("Test metrics (single final run):")
    print(json.dumps(test_metrics, indent=2))

    joblib.dump(best_model, ARTIFACTS_DIR / "model.joblib")
    feature_config = {
        "target": TARGET_COL,
        "required_features": FEATURES,
        "numeric_features": NUMERIC_COLS,
        "ordinal_features": ORDINAL_COLS,
        "nominal_features": NOMINAL_COLS,
        "ordinal_categories": {
            "ExterQual": QUALITY_ORDER[0],
        },
    }
    (ARTIFACTS_DIR / "feature_config.json").write_text(
        json.dumps(feature_config, indent=2),
        encoding="utf-8",
    )

    training_stats = {
        "median_sale_price": float(y_train.median()),
        "mean_sale_price": float(y_train.mean()),
        "q1_sale_price": float(y_train.quantile(0.25)),
        "q3_sale_price": float(y_train.quantile(0.75)),
        "min_sale_price": float(y_train.min()),
        "max_sale_price": float(y_train.max()),
        "selected_model": best_name,
        "test_metrics": test_metrics,
    }
    (ARTIFACTS_DIR / "training_stats.json").write_text(
        json.dumps(training_stats, indent=2),
        encoding="utf-8",
    )

    print("\nSaved artifacts:")
    print(f"- {ARTIFACTS_DIR / 'model.joblib'}")
    print(f"- {ARTIFACTS_DIR / 'feature_config.json'}")
    print(f"- {ARTIFACTS_DIR / 'training_stats.json'}")
    print(f"- {ARTIFACTS_DIR / 'model_comparison.csv'}")


if __name__ == "__main__":
    main()
