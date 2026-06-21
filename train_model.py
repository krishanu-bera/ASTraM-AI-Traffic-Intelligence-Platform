"""Train the ASTraM congestion prediction model and save app-ready artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler

from utils.data_processing import (
    add_historical_location_congestion,
    clean_model_features,
    engineer_features,
    identify_or_create_target,
    inspect_dataset,
    load_dataset,
)


DEFAULT_DATA = Path("data/Astram event data_anonymized.csv")
MODEL_DIR = Path("models")


def optional_models(random_state: int) -> Dict[str, object]:
    models = {}
    try:
        from xgboost import XGBClassifier

        models["XGBoost"] = XGBClassifier(
            objective="multi:softprob",
            eval_metric="mlogloss",
            random_state=random_state,
            n_jobs=1,
        )
    except Exception:
        pass
    return models


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric_cols = X.select_dtypes(include=[np.number, "bool"]).columns.tolist()
    categorical_cols = [col for col in X.columns if col not in numeric_cols]
    return ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]),
                numeric_cols,
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=5)),
                    ]
                ),
                categorical_cols,
            ),
        ],
        remainder="drop",
    )


def get_models(random_state: int) -> Dict[str, object]:
    models = {
        "Random Forest": RandomForestClassifier(
            n_estimators=220, max_depth=None, class_weight="balanced", random_state=random_state, n_jobs=1
        ),
        "Gradient Boosting": GradientBoostingClassifier(random_state=random_state),
        "Logistic Regression": LogisticRegression(max_iter=1500, class_weight="balanced"),
    }
    models.update(optional_models(random_state))
    return models


def param_spaces() -> Dict[str, Dict[str, list]]:
    return {
        "Random Forest": {
            "model__n_estimators": [160, 220, 320],
            "model__max_depth": [None, 8, 14],
            "model__min_samples_leaf": [1, 2, 4],
        },
        "Gradient Boosting": {
            "model__n_estimators": [100, 150, 220],
            "model__learning_rate": [0.03, 0.05, 0.1],
            "model__max_depth": [2, 3, 4],
            "model__subsample": [0.75, 0.9, 1.0],
        },
        "Logistic Regression": {"model__C": [0.3, 1.0, 3.0, 6.0]},
        "XGBoost": {
            "model__n_estimators": [160, 240],
            "model__max_depth": [3, 5],
            "model__learning_rate": [0.05, 0.1],
            "model__subsample": [0.8, 1.0],
        },
    }


def feature_importance(model: Pipeline) -> pd.DataFrame:
    preprocessor = model.named_steps["preprocess"]
    estimator = model.named_steps["model"]
    try:
        names = preprocessor.get_feature_names_out()
    except Exception:
        names = np.array([f"feature_{idx}" for idx in range(1, 1 + len(getattr(estimator, "feature_importances_", [])))])
    if hasattr(estimator, "feature_importances_"):
        values = estimator.feature_importances_
    elif hasattr(estimator, "coef_"):
        values = np.mean(np.abs(estimator.coef_), axis=0)
    else:
        values = np.zeros(len(names))
    n = min(len(names), len(values))
    return pd.DataFrame({"feature": names[:n], "importance": values[:n]}).sort_values("importance", ascending=False)


def train(data_path: Path, model_dir: Path, random_state: int = 42, n_iter: int = 4) -> Tuple[Pipeline, pd.DataFrame]:
    model_dir.mkdir(parents=True, exist_ok=True)
    df = load_dataset(data_path)

    inspection = inspect_dataset(df)
    print("\n================ DATASET INSPECTION ================")
    print(f"Shape: {inspection['shape'][0]} rows x {inspection['shape'][1]} columns")
    print("\nColumns:")
    print(inspection["columns"])
    print("\nData types:")
    print(pd.Series(inspection["dtypes"]).to_string())
    print("\nMissing values:")
    print(pd.Series(inspection["missing_values"]).to_string())
    print("\nUnique values for categorical columns:")
    for col, values in inspection["categorical_unique_values"].items():
        print(f"- {col}: {values}")
    print("\nSummary statistics:")
    print(inspection["summary_statistics"].head(30).to_string())
    (model_dir / "dataset_inspection.json").write_text(
        json.dumps(
            {
                "shape": inspection["shape"],
                "columns": inspection["columns"],
                "dtypes": inspection["dtypes"],
                "missing_values": inspection["missing_values"],
                "categorical_unique_values": inspection["categorical_unique_values"],
                "datetime_columns": inspection["datetime_columns"],
            },
            indent=2,
        )
    )
    inspection["summary_statistics"].to_csv(model_dir / "summary_statistics.csv")

    target, target_info = identify_or_create_target(df)
    print("\nTarget variable:")
    print(f"- Selected: {target_info['name']}")
    print(f"- Problem type: {target_info['problem_type']}")
    print(f"- Rationale: {target_info['reason']}")
    target.to_frame(target_info["name"]).to_csv(model_dir / "training_target.csv", index=False)
    (model_dir / "target_info.json").write_text(json.dumps(target_info, indent=2))

    engineered = engineer_features(df)
    engineered = add_historical_location_congestion(engineered, target)
    X = clean_model_features(engineered, target_name=str(target_info["name"]))
    X = X.drop(columns=[str(target_info["name"])], errors="ignore")

    label_encoder = LabelEncoder()
    y = pd.Series(label_encoder.fit_transform(target.astype(str)), index=X.index)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=random_state, stratify=y
    )
    preprocessor = build_preprocessor(X_train)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)

    rows = []
    fitted = {}
    for name, estimator in get_models(random_state).items():
        print(f"Training {name}...")
        pipe = Pipeline([("preprocess", preprocessor), ("model", estimator)])
        search = RandomizedSearchCV(
            pipe,
            param_distributions=param_spaces().get(name, {}),
            n_iter=n_iter,
            scoring="f1_weighted",
            cv=cv,
            n_jobs=1,
            random_state=random_state,
        )
        search.fit(X_train, y_train)
        best = search.best_estimator_
        pred = best.predict(X_test)
        probabilities = best.predict_proba(X_test) if hasattr(best, "predict_proba") else None
        roc_auc = np.nan
        if probabilities is not None:
            try:
                roc_auc = roc_auc_score(y_test, probabilities, multi_class="ovr", average="weighted")
            except Exception:
                pass
        cv_scores = cross_val_score(best, X_train, y_train, scoring="f1_weighted", cv=cv, n_jobs=1)
        rows.append(
            {
                "model": name,
                "accuracy": accuracy_score(y_test, pred),
                "precision": precision_score(y_test, pred, average="weighted", zero_division=0),
                "recall": recall_score(y_test, pred, average="weighted", zero_division=0),
                "f1": f1_score(y_test, pred, average="weighted", zero_division=0),
                "roc_auc": roc_auc,
                "cv_f1_mean": float(cv_scores.mean()),
                "cv_f1_std": float(cv_scores.std()),
                "best_params": json.dumps(search.best_params_),
            }
        )
        fitted[name] = best

    comparison = pd.DataFrame(rows).sort_values("f1", ascending=False)
    comparison.to_csv(model_dir / "model_comparison.csv", index=False)
    best_name = comparison.iloc[0]["model"]
    best_model = fitted[best_name]

    importance = feature_importance(best_model)
    importance.to_csv(model_dir / "feature_importance.csv", index=False)

    bundle = {
        "model": best_model,
        "label_encoder": label_encoder,
        "target_info": target_info,
        "feature_columns": X.columns.tolist(),
        "best_model_name": best_name,
        "model_comparison": comparison,
    }
    joblib.dump(bundle, model_dir / "congestion_model.pkl")

    scored = X_test.reset_index(drop=True).copy()
    pred = best_model.predict(X_test)
    scored["actual_congestion"] = label_encoder.inverse_transform(y_test)
    scored["predicted_congestion"] = label_encoder.inverse_transform(pred)
    if hasattr(best_model, "predict_proba"):
        proba = best_model.predict_proba(X_test)
        scored["risk_probability"] = proba.max(axis=1)
    scored.to_csv(model_dir / "holdout_predictions.csv", index=False)

    print(f"Best model: {best_name}")
    print(comparison.to_string(index=False))
    return best_model, comparison


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    parser.add_argument("--n-iter", type=int, default=4)
    parser.add_argument("--random-state", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(args.data, args.model_dir, args.random_state, args.n_iter)
