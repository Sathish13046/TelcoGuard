"""Logistic Regression training, persistence and prediction."""
from __future__ import annotations

import hashlib
import os
import tempfile
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score,
                             roc_curve)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from preprocessing import CONTRACTS, NUMERIC_COLUMNS

FEATURES = ["Contract", *NUMERIC_COLUMNS]
MODEL_PATH = Path(__file__).parent / "models" / "churn_model.joblib"
RANDOM_STATE = 42
MIN_PER_CLASS = 10
HIGH_RISK, MEDIUM_RISK = 0.70, 0.40


class ModelError(RuntimeError):
    """Training or prediction could not be completed."""


def data_fingerprint(df: pd.DataFrame) -> str:
    hashed = pd.util.hash_pandas_object(df[[*FEATURES, "Churn"]], index=False)
    return hashlib.sha256(hashed.values.tobytes()).hexdigest()


def build_pipeline() -> Pipeline:
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(handle_unknown="ignore")),
    ])
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    prep = ColumnTransformer([
        ("contract", categorical, ["Contract"]),
        ("numbers", numeric, NUMERIC_COLUMNS),
    ])
    return Pipeline([("preprocess", prep),
                     ("classifier", LogisticRegression(max_iter=1000))])


def _features(df: pd.DataFrame) -> pd.DataFrame:
    x = df[FEATURES].copy()
    x["Contract"] = x["Contract"].astype(object).where(x["Contract"].notna(), np.nan)
    for col in NUMERIC_COLUMNS:
        x[col] = pd.to_numeric(x[col], errors="coerce").astype(float)
    return x


def train_model(df: pd.DataFrame) -> dict:
    """Train on the labelled rows with an 80:20 stratified split."""
    labelled = df[df["Churn"].isin(["Yes", "No"])]
    y = (labelled["Churn"] == "Yes").astype(int)
    counts = y.value_counts()
    if len(counts) < 2 or counts.min() < MIN_PER_CLASS:
        raise ModelError(
            f"Training needs at least {MIN_PER_CLASS} 'Yes' and {MIN_PER_CLASS} 'No' "
            f"records. Found {int(counts.get(1, 0))} Yes and {int(counts.get(0, 0))} No.")
    x = _features(labelled)
    empty = [c for c in FEATURES if x[c].isna().all()]
    if empty:
        raise ModelError(f"No usable values in: {', '.join(empty)}.")

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
    try:
        pipeline = build_pipeline().fit(x_train, y_train)
    except ValueError as exc:
        raise ModelError(f"Model training failed: {exc}") from exc

    prob = pipeline.predict_proba(x_test)[:, 1]
    pred = (prob >= 0.5).astype(int)
    fpr, tpr, _ = roc_curve(y_test, prob)
    report = classification_report(
        y_test, pred, target_names=["Stayed (No)", "Left (Yes)"],
        output_dict=True, zero_division=0)
    return {
        "pipeline": pipeline,
        "metrics": {
            "accuracy": accuracy_score(y_test, pred),
            "precision": precision_score(y_test, pred, zero_division=0),
            "recall": recall_score(y_test, pred, zero_division=0),
            "f1": f1_score(y_test, pred, zero_division=0),
            "roc_auc": roc_auc_score(y_test, prob),
            "baseline_accuracy": float(max(y_test.mean(), 1 - y_test.mean())),
            "recall_at_alert": recall_score(y_test, prob >= MEDIUM_RISK, zero_division=0),
        },
        "confusion": confusion_matrix(y_test, pred, labels=[0, 1]),
        "roc": (fpr, tpr),
        "report": pd.DataFrame({k: v for k, v in report.items()
                                if isinstance(v, dict)}).T,
        "train_rows": len(x_train),
        "test_rows": len(x_test),
        "fingerprint": data_fingerprint(df),
        "sklearn_version": sklearn.__version__,
        "trained_at": datetime.now().strftime("%d %b %Y, %H:%M"),
    }


def save_model(bundle: dict, path: Path = MODEL_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    os.close(handle)
    try:
        joblib.dump(bundle, temp)
        os.replace(temp, path)
    finally:
        if os.path.exists(temp):
            os.remove(temp)


def load_model(fingerprint: str, path: Path = MODEL_PATH) -> dict | None:
    """Return the saved model only if it matches this data and library version.

    Joblib files can run code when opened, so only load files this app created.
    """
    if not path.exists():
        return None
    try:
        bundle = joblib.load(path)
        if (bundle["fingerprint"] == fingerprint
                and bundle["sklearn_version"] == sklearn.__version__):
            return bundle
    except Exception:  # a damaged or old file is simply rebuilt
        return None
    return None


def predict_probability(bundle: dict, df: pd.DataFrame) -> np.ndarray:
    try:
        return bundle["pipeline"].predict_proba(_features(df))[:, 1]
    except (KeyError, ValueError) as exc:
        raise ModelError(f"Prediction failed: {exc}") from exc


def validate_input(contract: str, tenure: float, monthly: float) -> None:
    if contract not in CONTRACTS:
        raise ModelError("Choose a valid contract type.")
    if tenure is None or monthly is None:
        raise ModelError("Enter both tenure and monthly charges.")
    if not (np.isfinite(tenure) and np.isfinite(monthly)) or tenure < 0 or monthly < 0:
        raise ModelError("Tenure and monthly charges must be zero or more.")


def risk_level(probability: float) -> str:
    if probability >= HIGH_RISK:
        return "High"
    if probability >= MEDIUM_RISK:
        return "Medium"
    return "Low"
