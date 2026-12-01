---
title: Telco Customer Churn Intelligence Dashboard
emoji: 📊
colorFrom: blue
colorTo: indigo
sdk: streamlit
sdk_version: 1.39.0
app_file: app.py
pinned: false
license: mit
---

<p align="center">
  <img src="https://img.shields.io/badge/Language-Python%203.10+-3776AB?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/ML%20Core-XGBoost-EB5424" alt="XGBoost">
  <img src="https://img.shields.io/badge/Dashboard-Streamlit-FF4B4B?logo=streamlit&logoColor=white" alt="Streamlit">
  <img src="https://img.shields.io/badge/Visuals-Plotly-3F4F75?logo=plotly&logoColor=white" alt="Plotly">
  <a href="https://huggingface.co/spaces/achotanibhavikoffice-ui/telecom-churn-demo"><img src="https://img.shields.io/badge/Live%20Demo-Hugging%20Face%20Spaces-FFD21E?logo=huggingface&logoColor=black" alt="Live Demo on Hugging Face"></a>
  <a href="https://github.com/achotanibhavikoffice-ui/telecom/actions/workflows/ci.yml"><img src="https://github.com/achotanibhavikoffice-ui/telecom/actions/workflows/ci.yml/badge.svg" alt="Telco Churn CI"></a>
  <a href="https://orcid.org/0009-0006-3098-6175"><img src="https://img.shields.io/badge/ORCID-0009--0006--3098--6175-A6CE39?logo=orcid&logoColor=white" alt="ORCID: 0009-0006-3098-6175"></a>
  <img src="https://img.shields.io/badge/License-MIT-green.svg" alt="MIT License">
</p>

# Predicting Customer Churn in the Telecommunications Industry Using XGBoost with Explainable Dashboard Integration

An end-to-end predictive analytics and machine learning pipeline that identifies at-risk subscribers in the telecommunications sector. This repository pairs an optimized gradient-boosted ensemble model with an interactive Streamlit business intelligence dashboard to operationalize data-driven customer retention strategies.

## 📌 Project Overview
Customer churn—the voluntary termination of service subscriptions—poses significant financial challenges in the subscription economy. Recognizing that acquiring a new customer costs 5× to 25× more than retaining an existing one, this project delivers a proactive retention framework.

By analyzing an analytical corpus of **anonymized telecom subscribers**, the system processes 21 multi-modal features spanning customer demographics, account structures, billing habits, and network configurations to compute individual churn probabilities.

### 🚀 Key Features
* **Decoupled ML Pipeline:** Clean, reproducible pipeline covering raw data ingestion, feature alignment (`churn_utils.py`), and serialized inference using an `XGBoost` classifier.
* **Feature Engineering Engine:** Constructs composite signals (e.g., active add-on service counts, encoded internet indicators) to condense sparse feature spaces into high-gain inputs.
* **Operational Streamlit Dashboard:** Renders real-time, interactive single-user inference panels alongside cohort segmentation tabs, box plots, and correlation heatmaps for non-technical stakeholders.
* **Risk Threshold Tuning:** Implements a recall-oriented decision threshold (`0.30`) to catch high-risk customers before they churn.
* **Automated Tests & CI:** Includes a `pytest` suite (`tests/test_churn.py`) and GitHub Actions CI verifying model loading, feature alignment, KPI edge cases, and CSV schema integrity.

---

## 🛠️ Tech Stack & Architecture

*(See [ARCHITECTURE.md](ARCHITECTURE.md) for the full Mermaid pipeline diagram and module overview.)*

```mermaid
flowchart LR
    A[Subscriber Form / CSV Upload] --> B[churn_utils.py<br/>One-Hot Encoding & Reindex]
    B --> C[(churn_model.pkl<br/>XGBoost Classifier)]
    C --> D[Threshold Gate p > 0.30]
    D --> E[Streamlit + Plotly Dashboard]
```

* **Language:** Python 3.10+
* **Machine Learning Core:** XGBoost, Scikit-Learn
* **Data Engineering:** Pandas, NumPy
* **Deployment & Visualization:** Streamlit, Plotly Express
* **Model Serialization:** Joblib

```text
telecom/
├── app.py                      # Streamlit Web Application & Interactive Dashboard
├── churn_utils.py              # Decoupled Inference, Feature Alignment & KPI Helpers
├── churn_model.pkl             # Serialized, Trained XGBoost Classifier Binary
├── churn_research_paper.pdf    # Accompanying Research Paper
├── telco_large.csv             # Primary Subscriber Cohort Dataset
├── telco_sample.csv            # Sample Dataset for Quick Exploration & Testing
├── requirements.txt            # Python Dependencies
├── tests/
│   └── test_churn.py           # Pytest Suite for Model, Encoding & KPI Edge Cases
├── .github/workflows/ci.yml    # GitHub Actions CI Pipeline
├── ARCHITECTURE.md             # Pipeline Architecture Diagram & Module Guide
└── README.md                   # Repository Documentation
```

## 📊 Dataset Specifications & Features

The repository ships with `telco_large.csv` and `telco_sample.csv` across 5 distinct subscriber dimensions:

| Domain | Feature Name | Data Type | Description / Sample Values |
| :--- | :--- | :--- | :--- |
| **Demographics** | `gender`, `SeniorCitizen`, `Partner`, `Dependents` | Categorical / Binary | Household composition, gender distribution, and age brackets. |
| **Account** | `tenure`, `Contract`, `PaymentMethod` | Continuous / Ordinal | Subscription age (0–72 months), billing frequency, and payment type. |
| **Billing** | `MonthlyCharges`, `TotalCharges` | Continuous Float | Financial commitment values ranging from $20.11 to $7,992.74. |
| **Network** | `InternetService`, `OnlineSecurity`, `TechSupport` | Nominal Multi-class | Core connection architecture (DSL, Fiber Optic) and add-on profiles. |
| **Target** | `Churn` | Binary Categorical | Final classification state (**Yes** = Churned, **No** = Retained). |

---

## 🔬 Modeling & Key Empirical Findings

### 1. Feature Importance Dominance
The underlying gradient-boosting tree splits reveal that customer risk is heavily concentrated within structural accounts rather than demographic classifications. Two primary features account for **65.8% of total predictive gain**:
* `Contract_Month-to-month` (41.5%): Indicating that flexible, contract-free parameters present zero switching costs for subscribers.
* `InternetService_Fiber optic` (24.3%): Highlighting a vital pricing sensitivity or delivery expectation mismatch at the premium technology tier.

### 2. Cohort Analytics
* **Tenure Differential:** Churned customers exhibit a significantly shorter mean tenure (**33.1 months**) compared to loyal subscribers (**37.6 months**).
* **Frictionless Payments:** Subscribers utilizing credit card auto-pay configurations demonstrate the lowest churn rate (**16.8%**), establishing automated payment structures as effective retention anchors.

---

## 💻 Installation & Local Deployment

### 1. Clone the repository
```bash
git clone https://github.com/achotanibhavikoffice-ui/telecom.git
cd telecom
```

### 2. Create and activate a virtual environment
```bash
# macOS / Linux
python3 -m venv venv
source venv/bin/activate

# Windows
python -m venv venv
venv\Scripts\activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Launch the dashboard
```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser and upload `telco_sample.csv` or `telco_large.csv` to explore cohort insights.

### 5. Run unit tests
```bash
pip install pytest
pytest tests/ -v
```

---

## 📈 Dashboard Interface Modules

1. **Individual Inference Panel:** A contextual sidebar allowing account managers to input custom customer configurations manually, generating real-time churn probability and risk classification.
2. **Dynamic KPI Metrics:** Computes overall cohort churn distributions, billing means, and tenure baselines directly from the uploaded CSV dataset.
3. **Contractual Segments:** Uses Plotly Express to visualize churn rates across contract types and highlights the highest-risk segment.
4. **Billing & Correlation Views:** Renders monthly charge distribution box plots, payment-method comparisons, and a numeric correlation heatmap.

---

## 🔮 Future Engineering Roadmap

* **Advanced Class Rebalancing:** Integrating `SMOTE` into the training pipeline to further improve minority-class recall.
* **Live SHAP Visualizers:** Embedding interactive per-prediction SHAP waterfall plots directly inside the Streamlit sidebar.
* **Longitudinal Engineering:** Incorporating temporal billing changes, support ticket volume, and usage decay features.

---

## 🎓 Academic Affiliation & Mentorship

This project was designed and built within the **Department of Information Technology, Thadomal Shahani Engineering College (TSEC), University of Mumbai**, for the Academic Year 2025–2026.

* **Principal Investigator:** Bhavik Achotani (`achotanibhavikoffice@gmail.com`)
* **Academic Supervisor:** Dr. Mukesh Israni

---

Developed with 💻, 📊, and Python. Open-sourced under the MIT License.
