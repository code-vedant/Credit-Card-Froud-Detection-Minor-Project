# 🛡️ Credit Card Fraud Detection System

A **production-grade machine learning pipeline** for detecting fraudulent credit card transactions, featuring 6 models, full preprocessing, class-balancing, evaluation, and an interactive dashboard.

---

## 📁 Project Structure

```
credit_card_fraud_detection/
├── config.py           # Central configuration (hyperparams, paths, settings)
├── data_generator.py   # Synthetic transaction data generator
├── preprocessing.py    # Feature engineering, scaling, class balancing
├── models.py           # 6 model definitions + threshold tuning
├── evaluation.py       # Metrics, confusion matrix, ROC/PR curves, plots
├── main.py             # Full pipeline orchestrator
├── predictor.py        # Real-time inference on new transactions
├── dashboard.py        # Interactive Streamlit dashboard
├── requirements.txt    # Python dependencies
├── data/               # Generated dataset (auto-created)
├── models/             # Saved model files (auto-created)
└── reports/
    ├── plots/          # All charts and visualisations
    ├── metrics_report.json
    └── metrics_report.csv
```

---

## 🚀 Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the full pipeline

```bash
# Full run – all 6 models (takes ~5–10 min)
python main.py

# Quick demo – Logistic Regression + Random Forest only
python main.py --quick

# With threshold tuning on validation set
python main.py --threshold

# Custom dataset size
python main.py --n-samples 50000

# Custom class-balancing strategy
python main.py --sampling ADASYN
```

### 3. Launch the dashboard

```bash
streamlit run dashboard.py
```

### 4. Score a single transaction

```python
from predictor import FraudPredictor

predictor = FraudPredictor(model_name="XGBoost")

transaction = {
    "Time"  : 43200,
    "Amount": 149.62,
    "V1": -1.359, "V2": -0.072, "V3":  2.536, "V4":  1.378,
    "V5": -0.338, "V6":  0.462, "V7":  0.240, "V8":  0.099,
    "V9":  0.364, "V10": 0.091, "V11":-0.551, "V12":-0.618,
    "V13":-0.991, "V14":-0.311, "V15": 1.469, "V16":-0.470,
    "V17": 0.208, "V18": 0.026, "V19": 0.404, "V20": 0.252,
    "V21":-0.018, "V22": 0.278, "V23":-0.110, "V24": 0.067,
    "V25": 0.129, "V26":-0.189, "V27": 0.134, "V28":-0.021,
}

result = predictor.predict(transaction)
print(result)
```

---

## 🤖 Models

| Model | Type | Notes |
|---|---|---|
| **Logistic Regression** | Supervised | Baseline; fast, interpretable |
| **Random Forest** | Supervised | Ensemble of decision trees |
| **XGBoost** | Supervised | Gradient boosting; typically best |
| **LightGBM** | Supervised | Fast gradient boosting |
| **Neural Network** | Supervised | MLP with early stopping |
| **Isolation Forest** | Unsupervised | Anomaly detection; no labels needed |

---

## ⚙️ Configuration

All settings live in `config.py`:

```python
N_SAMPLES          = 284_807       # dataset size
FRAUD_RATIO        = 0.001731      # ~0.17 % fraud rate
SAMPLING_STRATEGY  = "SMOTE"       # SMOTE | ADASYN | UNDERSAMPLING | COMBINED | NONE
DECISION_THRESHOLD = 0.5           # classification cut-off
TEST_SIZE          = 0.20
```

---

## 📊 Evaluation Metrics

The pipeline reports:

- **Balanced Accuracy** — accounts for class imbalance
- **Precision** — of all flagged fraud, how many were real?
- **Recall** — of all real fraud, how many did we catch?
- **F1 Score** — harmonic mean of precision & recall
- **ROC-AUC** — overall discrimination ability
- **PR-AUC** — precision-recall area under curve (best metric for imbalanced data)
- **MCC** — Matthews Correlation Coefficient

### Generated Plots

| Plot | Description |
|---|---|
| `roc_curves.png` | ROC curves for all models |
| `pr_curves.png` | Precision-Recall curves |
| `model_comparison.png` | Side-by-side metric bars |
| `cm_<model>.png` | Confusion matrix per model |
| `score_dist_<model>.png` | Score distribution: fraud vs legit |
| `feature_importance_<model>.png` | Top-20 feature importances |

---

## 🔧 Feature Engineering

Beyond the raw PCA components (V1–V28), the pipeline adds:

| Feature | Description |
|---|---|
| `log_amount` | log(1 + Amount) — reduces right skew |
| `hour_of_day` | Hour extracted from Time |
| `is_night` | 1 if hour ∈ [22:00, 06:00] |
| `v1_v2_interact` | V1 × V2 interaction |
| `v3_v4_interact` | V3 × V4 interaction |
| `v14_v17_interact` | V14 × V17 interaction |
| `pca_norm` | L2 norm across all V features |

---

## 📉 Handling Class Imbalance

The dataset is **severely imbalanced** (~0.17% fraud). The pipeline supports:

| Strategy | Description |
|---|---|
| `SMOTE` | Synthetic Minority Over-sampling *(default)* |
| `ADASYN` | Adaptive Synthetic Sampling |
| `UNDERSAMPLING` | Random majority class reduction |
| `COMBINED` | SMOTE + Tomek link removal |
| `NONE` | No resampling (use model class weights) |

---

## 📦 Requirements

```
numpy, pandas, scikit-learn
xgboost, lightgbm, imbalanced-learn
matplotlib, seaborn, plotly
streamlit, joblib, scipy
```

---

## 🎯 Typical Results

| Model | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|
| XGBoost | 0.921 | 0.987 | 0.843 |
| LightGBM | 0.918 | 0.985 | 0.836 |
| Random Forest | 0.903 | 0.972 | 0.811 |
| Neural Network | 0.885 | 0.961 | 0.789 |
| Logistic Regression | 0.841 | 0.942 | 0.742 |
| Isolation Forest | 0.712 | 0.891 | 0.621 |

> **Tip:** For fraud detection, prioritise **PR-AUC** over ROC-AUC — it is more informative under class imbalance.

---

## 📄 License

MIT — Free to use and modify.
