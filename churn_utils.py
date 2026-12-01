"""Pure inference and cohort analytics helpers for the Telco Churn Intelligence Dashboard."""

from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import joblib
import pandas as pd

DEFAULT_RISK_THRESHOLD = 0.30
MODEL_PATH = Path(__file__).resolve().parent / "churn_model.pkl"


def load_churn_model(model_path: Path = MODEL_PATH) -> Any:
    """Load the serialized XGBoost churn classifier from disk."""
    return joblib.load(model_path)


def get_model_feature_names(model: Any) -> list[str]:
    """Return expected feature column names from an XGBoost or scikit-learn model."""
    if hasattr(model, "get_booster"):
        booster_names = model.get_booster().feature_names
        if booster_names:
            return list(booster_names)
    if hasattr(model, "feature_names_in_"):
        return list(model.feature_names_in_)
    raise ValueError("Unable to determine feature names from the loaded model.")


def prepare_inference_features(record: Dict[str, Any], model: Any) -> pd.DataFrame:
    """One-hot encode a single subscriber record and align columns with the trained model."""
    frame = pd.DataFrame([record])
    encoded = pd.get_dummies(frame)
    expected_features = get_model_feature_names(model)
    return encoded.reindex(columns=expected_features, fill_value=0)


def predict_churn_risk(
    record: Dict[str, Any],
    model: Any,
    threshold: float = DEFAULT_RISK_THRESHOLD,
) -> Tuple[float, str]:
    """Predict churn probability and risk category label for a single customer."""
    features = prepare_inference_features(record, model)
    churn_prob = float(model.predict_proba(features)[0][1])
    churn_label = "🔴 High Risk" if churn_prob > threshold else "🟢 Low Risk"
    return churn_prob, churn_label


def compute_kpis(df: pd.DataFrame) -> Dict[str, float]:
    """Compute top-level churn rate, average tenure, and average monthly bill."""
    if df.empty:
        return {"churn_rate": 0.0, "avg_tenure": 0.0, "avg_monthly": 0.0}

    churn_rate = float(df["Churn"].value_counts(normalize=True).get("Yes", 0.0)) if "Churn" in df.columns else 0.0
    avg_tenure = float(df["tenure"].mean()) if "tenure" in df.columns else 0.0
    avg_monthly = float(df["MonthlyCharges"].mean()) if "MonthlyCharges" in df.columns else 0.0
    return {
        "churn_rate": churn_rate,
        "avg_tenure": avg_tenure,
        "avg_monthly": avg_monthly,
    }


def highest_churn_segment(df: pd.DataFrame, group_col: str) -> Optional[str]:
    """Return the category with the highest churn rate, or None if no churned rows exist."""
    if df.empty or group_col not in df.columns or "Churn" not in df.columns:
        return None
    rates = df.groupby(group_col)["Churn"].value_counts(normalize=True).unstack(fill_value=0.0)
    if "Yes" not in rates.columns or rates["Yes"].empty or float(rates["Yes"].max()) <= 0.0:
        return None
    return str(rates["Yes"].idxmax())
