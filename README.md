# ⚖️ Insurance Claim Settlement Bias Analyzer

A comprehensive Streamlit dashboard for detecting and analysing bias in insurance claim settlement processes.

## 5 Analysis Modules

| Tab | Description |
|-----|-------------|
| 📊 Overview & Descriptive | Cross-tabulations, histograms, descriptive stats against policy status |
| 🔍 Diagnostic Bias Analysis | Chi-square tests, heatmaps, team/income/age bias deep-dives |
| 🤖 ML Model Training | KNN · Decision Tree · Random Forest · Gradient Boosted with full feature engineering |
| 📈 Model Evaluation | Confusion matrices (FP/FN %), ROC curves, Precision/Recall/F1 |
| 📋 Findings | Auto-generated bias alerts, FP/FN interpretation, recommendations |

## Quick Start — Local

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run
streamlit run app.py
```

## Deploy to Streamlit Cloud (Free)

1. Push this folder to a **GitHub repository** (public or private)
2. Visit https://share.streamlit.io → **New App**
3. Select your repo → Main file path: `app.py`
4. Click **Deploy** — live in ~90 seconds

## Upload Your Own Data

Use the **Upload Claims CSV** button in the sidebar.

**Required columns:**
`Claim_ID`, `Age_Group`, `Income_Bracket`, `Settlement_Team`, `Policy_Type`,
`Claim_Amount`, `Claim_Duration_Days`, `Premium_Amount`, `Num_Prior_Claims`,
`Policy_Tenure_Years`, `Gender`, `Region`, `Settlement_Status`

## Bias Embedded in Demo Dataset

| Factor | Effect on Settlement Probability |
|--------|-----------------------------------|
| Team B | −18 pp |
| Low Income (<30K) | −20 pp |
| Age 60+ | −12 pp |
| High Claim Amount (>P75) | −10 pp |
| Team D | +10 pp |
| Premium Income (150K+) | +15 pp |
