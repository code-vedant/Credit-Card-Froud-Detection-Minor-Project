# ============================================================
#  config.py — Central configuration for all modules
# ============================================================

import os

# ── Paths ────────────────────────────────────────────────────
BASE_DIR        = os.path.dirname(os.path.abspath(__file__))
DATA_DIR        = os.path.join(BASE_DIR, "data")
MODEL_DIR       = os.path.join(BASE_DIR, "models")
REPORT_DIR      = os.path.join(BASE_DIR, "reports")
PLOT_DIR        = os.path.join(REPORT_DIR, "plots")

for d in [DATA_DIR, MODEL_DIR, REPORT_DIR, PLOT_DIR]:
    os.makedirs(d, exist_ok=True)

# ── Dataset ──────────────────────────────────────────────────
RANDOM_STATE    = 42
N_SAMPLES       = 284_807          # mirrors Kaggle creditcard.csv size
FRAUD_RATIO     = 0.001731         # ~492 frauds out of 284,807
TEST_SIZE       = 0.20
VAL_SIZE        = 0.10             # fraction of training set

# ── Feature names ────────────────────────────────────────────
PCA_FEATURES    = [f"V{i}" for i in range(1, 29)]
AMOUNT_FEATURE  = "Amount"
TIME_FEATURE    = "Time"
TARGET          = "Class"          # 0 = legit, 1 = fraud

ALL_FEATURES    = PCA_FEATURES + [AMOUNT_FEATURE, TIME_FEATURE]

# ── Sampling strategy ────────────────────────────────────────
SAMPLING_STRATEGY = "SMOTE"        # options: SMOTE | ADASYN | UNDERSAMPLING | COMBINED

# ── Thresholds & scoring ─────────────────────────────────────
DECISION_THRESHOLD  = 0.5          # adjustable for precision/recall trade-off
SCORING_METRIC      = "f1"         # used in cross-validation

# ── Model hyperparameters ────────────────────────────────────
LR_PARAMS = {
    "C": 0.1,
    "max_iter": 1000,
    "solver": "lbfgs",
    "class_weight": "balanced",
    "random_state": RANDOM_STATE,
}

RF_PARAMS = {
    "n_estimators": 200,
    "max_depth": 10,
    "min_samples_split": 5,
    "min_samples_leaf": 2,
    "class_weight": "balanced",
    "random_state": RANDOM_STATE,
    "n_jobs": -1,
}

XGB_PARAMS = {
    "n_estimators": 300,
    "max_depth": 6,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "scale_pos_weight": 577,       # ratio of negatives to positives
    "eval_metric": "aucpr",
    "use_label_encoder": False,
    "random_state": RANDOM_STATE,
    "n_jobs": -1,
}

LGBM_PARAMS = {
    "n_estimators": 300,
    "max_depth": 6,
    "learning_rate": 0.05,
    "num_leaves": 31,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "class_weight": "balanced",
    "random_state": RANDOM_STATE,
    "n_jobs": -1,
    "verbose": -1,
}

ISOLATION_FOREST_PARAMS = {
    "n_estimators": 200,
    "contamination": FRAUD_RATIO,
    "random_state": RANDOM_STATE,
    "n_jobs": -1,
}
