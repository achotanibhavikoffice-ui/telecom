from pathlib import Path

import pandas as pd
import pytest

from churn_utils import (
    compute_kpis,
    get_model_feature_names,
    highest_churn_segment,
    load_churn_model,
    predict_churn_risk,
    prepare_inference_features,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_model_loads_and_exposes_features():
    model = load_churn_model()
    features = get_model_feature_names(model)
    assert len(features) > 0


def test_individual_prediction_bounds_and_threshold():
    model = load_churn_model()
    sample_customer = {
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "No",
        "Dependents": "No",
        "tenure": 2,
        "InternetService": "Fiber optic",
        "Contract": "Month-to-month",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 95.0,
        "TotalCharges": 190.0,
    }
    encoded = prepare_inference_features(sample_customer, model)
    assert list(encoded.columns) == get_model_feature_names(model)

    prob, label = predict_churn_risk(sample_customer, model, threshold=0.30)
    assert 0.0 <= prob <= 1.0
    assert label in {"🔴 High Risk", "🟢 Low Risk"}


def test_datasets_exist_and_compute_kpis():
    for filename in ("telco_sample.csv", "telco_large.csv"):
        df = pd.read_csv(REPO_ROOT / filename)
        assert not df.empty
        for required_col in ("Contract", "InternetService", "MonthlyCharges", "tenure", "Churn"):
            assert required_col in df.columns

        kpis = compute_kpis(df)
        assert 0.0 <= kpis["churn_rate"] <= 1.0
        assert kpis["avg_tenure"] >= 0.0
        assert kpis["avg_monthly"] > 0.0

        top_contract = highest_churn_segment(df, "Contract")
        assert top_contract in set(df["Contract"].unique())


def test_edge_cases_empty_and_zero_churn_dataframe():
    empty_kpis = compute_kpis(pd.DataFrame())
    assert empty_kpis == {"churn_rate": 0.0, "avg_tenure": 0.0, "avg_monthly": 0.0}
    assert highest_churn_segment(pd.DataFrame(), "Contract") is None

    no_churn_df = pd.DataFrame(
        {
            "Contract": ["One year", "Two year"],
            "Churn": ["No", "No"],
            "tenure": [24, 48],
            "MonthlyCharges": [55.0, 65.0],
        }
    )
    assert compute_kpis(no_churn_df)["churn_rate"] == pytest.approx(0.0)
    assert highest_churn_segment(no_churn_df, "Contract") is None
