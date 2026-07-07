"""
Customer Churn Prediction — Training Pipeline
Trains and compares ensemble models (Random Forest, Gradient Boosting, XGBoost),
selects the best by ROC-AUC on a held-out test set, and persists the full
inference pipeline (preprocessing + model) as a single artifact.
"""

import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "telco_churn.csv"
MODEL_DIR = BASE_DIR / "model"
ARTIFACT_PATH = MODEL_DIR / "churn_pipeline.joblib"
METRICS_PATH = MODEL_DIR / "metrics.json"

TARGET = "Churn"
ID_COL = "customerID"


def load_and_clean(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)

    # TotalCharges has some blank strings for brand-new customers (tenure=0);
    # coerce to numeric and impute later via the pipeline.
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    df[TARGET] = df[TARGET].map({"Yes": 1, "No": 0})
    df = df.drop(columns=[ID_COL])
    return df


def build_pipeline(numeric_features, categorical_features, estimator):
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )

    return Pipeline(steps=[("preprocessor", preprocessor), ("classifier", estimator)])


def main():
    df = load_and_clean(DATA_PATH)

    X = df.drop(columns=[TARGET])
    y = df[TARGET]

    numeric_features = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
    categorical_features = X.select_dtypes(include=["object"]).columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    candidates = {
        "random_forest": RandomForestClassifier(
            n_estimators=300, max_depth=8, min_samples_leaf=5, random_state=42, n_jobs=-1
        ),
        "gradient_boosting": GradientBoostingClassifier(
            n_estimators=200, max_depth=3, learning_rate=0.05, random_state=42
        ),
        "xgboost": XGBClassifier(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1,
        ),
    }

    results = {}
    fitted_pipelines = {}

    for name, estimator in candidates.items():
        pipe = build_pipeline(numeric_features, categorical_features, estimator)
        pipe.fit(X_train, y_train)

        proba = pipe.predict_proba(X_test)[:, 1]
        preds = pipe.predict(X_test)

        results[name] = {
            "roc_auc": round(roc_auc_score(y_test, proba), 4),
            "accuracy": round(accuracy_score(y_test, preds), 4),
            "f1": round(f1_score(y_test, preds), 4),
        }
        fitted_pipelines[name] = pipe
        print(f"\n=== {name} ===")
        print(json.dumps(results[name], indent=2))
        print(classification_report(y_test, preds, target_names=["No Churn", "Churn"]))

    best_name = max(results, key=lambda n: results[n]["roc_auc"])
    best_pipeline = fitted_pipelines[best_name]

    print(f"\nBest model: {best_name} (ROC-AUC={results[best_name]['roc_auc']})")

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(
        {
            "pipeline": best_pipeline,
            "model_name": best_name,
            "numeric_features": numeric_features,
            "categorical_features": categorical_features,
            "feature_order": X.columns.tolist(),
        },
        ARTIFACT_PATH,
    )

    with open(METRICS_PATH, "w") as f:
        json.dump({"comparison": results, "best_model": best_name}, f, indent=2)

    print(f"\nSaved pipeline -> {ARTIFACT_PATH}")
    print(f"Saved metrics  -> {METRICS_PATH}")


if __name__ == "__main__":
    main()
