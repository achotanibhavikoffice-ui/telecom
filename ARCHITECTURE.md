# Telco Customer Churn Intelligence — Architecture

## End-to-End ML & Dashboard Pipeline

```mermaid
flowchart LR
    subgraph Inputs["Subscriber & Cohort Inputs"]
        FORM[Sidebar Individual Subscriber Form<br/>10 Core Account & Billing Fields]
        CSV[Uploaded Telco CSV Cohort<br/>telco_sample.csv / telco_large.csv]
    end

    subgraph Core["Inference & Analytics Engine (churn_utils.py)"]
        ENC[One-Hot Encoding & Feature Alignment<br/>reindex to XGBoost booster feature space]
        MODEL[(Serialized XGBoost Classifier<br/>churn_model.pkl)]
        THRESH[Recall-Optimized Threshold Gate<br/>p > 0.30 → High Risk]
        KPI[Cohort KPI & Segment Aggregator<br/>Churn Rate · Avg Tenure · Monthly Bill]
    end

    subgraph UI["Streamlit + Plotly Dashboard (app.py)"]
        RISK[Real-Time Risk Gauge & Probability]
        TABS[4 Interactive Analytics Tabs<br/>Contracts · Billing · Services · Correlation]
    end

    FORM --> ENC --> MODEL --> THRESH --> RISK
    CSV --> KPI --> TABS
```

## Module Structure

- `app.py` — Streamlit UI layout, sidebar prediction panel, CSV upload flow, and Plotly cohort charts.
- `churn_utils.py` — Decoupled model loading, feature alignment, threshold classification, and cohort KPI helpers.
- `churn_model.pkl` — Serialized XGBoost classifier trained on the Telco Churn analytical corpus.
- `telco_sample.csv` / `telco_large.csv` — Sample and full subscriber CSV datasets for dashboard exploration and automated testing.
- `tests/test_churn.py` — Pytest test suite validating model loading, feature encoding, probability bounds, dataset schemas, and edge cases.
