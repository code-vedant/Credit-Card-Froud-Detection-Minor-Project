# ============================================================
#  models.py — Model definitions, training, saving & loading
# ============================================================

import numpy as np
import pandas as pd
import joblib, os, time, warnings
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, IsolationForest
from sklearn.svm import SVC
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.neural_network import MLPClassifier

from config import (
    MODEL_DIR, RANDOM_STATE, DECISION_THRESHOLD,
    LR_PARAMS, RF_PARAMS, XGB_PARAMS, LGBM_PARAMS,
    ISOLATION_FOREST_PARAMS,
)

warnings.filterwarnings("ignore")


# ── Base wrapper ─────────────────────────────────────────────

class FraudModel:
    """
    Thin wrapper around any scikit-learn-compatible estimator.
    Provides unified fit / predict / predict_proba / save / load API.
    """

    def __init__(self, name: str, estimator):
        self.name       = name
        self.estimator  = estimator
        self.train_time = None

    def fit(self, X, y):
        t0 = time.time()
        self.estimator.fit(X, y)
        self.train_time = time.time() - t0
        print(f"[{self.name}] Trained in {self.train_time:.1f}s")
        return self

    def predict(self, X, threshold: float = DECISION_THRESHOLD) -> np.ndarray:
        if hasattr(self.estimator, "predict_proba"):
            proba = self.estimator.predict_proba(X)[:, 1]
            return (proba >= threshold).astype(int)
        return self.estimator.predict(X)

    def predict_proba(self, X) -> np.ndarray:
        if hasattr(self.estimator, "predict_proba"):
            return self.estimator.predict_proba(X)[:, 1]
        if hasattr(self.estimator, "decision_function"):
            scores = self.estimator.decision_function(X)
            # normalise to [0,1]
            return (scores - scores.min()) / (scores.max() - scores.min() + 1e-9)
        raise AttributeError(f"{self.name} has no probability output.")

    def save(self):
        path = os.path.join(MODEL_DIR, f"{self.name.lower().replace(' ', '_')}.pkl")
        joblib.dump(self.estimator, path)
        print(f"[{self.name}] Model saved → {path}")
        return path

    def load(self):
        path = os.path.join(MODEL_DIR, f"{self.name.lower().replace(' ', '_')}.pkl")
        self.estimator = joblib.load(path)
        print(f"[{self.name}] Model loaded ← {path}")
        return self


# ── Individual model factories ───────────────────────────────

def logistic_regression() -> FraudModel:
    return FraudModel("Logistic Regression",
                      LogisticRegression(**LR_PARAMS))


def random_forest() -> FraudModel:
    return FraudModel("Random Forest",
                      RandomForestClassifier(**RF_PARAMS))


def xgboost_model() -> FraudModel:
    params = XGB_PARAMS.copy()
    params.pop("use_label_encoder", None)
    return FraudModel("XGBoost",
                      XGBClassifier(**params, verbosity=0))


def lightgbm_model() -> FraudModel:
    return FraudModel("LightGBM",
                      LGBMClassifier(**LGBM_PARAMS))


def neural_network() -> FraudModel:
    return FraudModel("Neural Network",
                      MLPClassifier(
                          hidden_layer_sizes=(128, 64, 32),
                          activation="relu",
                          solver="adam",
                          alpha=1e-4,
                          learning_rate_init=1e-3,
                          max_iter=200,
                          early_stopping=True,
                          validation_fraction=0.1,
                          random_state=RANDOM_STATE,
                      ))


def isolation_forest_model() -> FraudModel:
    """Unsupervised anomaly detector (does not use labels during fit)."""
    return FraudModel("Isolation Forest",
                      IsolationForest(**ISOLATION_FOREST_PARAMS))


# ── Isolation Forest special handling ────────────────────────

class IsolationFraudWrapper(FraudModel):
    """
    Wraps IsolationForest so it integrates with the supervised API.
    IsolationForest.predict → {-1, 1} ; we convert to {1, 0}.
    """

    def fit(self, X, y=None):
        t0 = time.time()
        self.estimator.fit(X)
        self.train_time = time.time() - t0
        print(f"[{self.name}] Trained in {self.train_time:.1f}s (unsupervised)")
        return self

    def predict(self, X, threshold=None):
        raw = self.estimator.predict(X)
        # IsolationForest: -1 = anomaly (fraud), 1 = normal
        return np.where(raw == -1, 1, 0)

    def predict_proba(self, X):
        scores = -self.estimator.score_samples(X)   # higher = more anomalous
        # normalise to [0,1]
        mn, mx = scores.min(), scores.max()
        return (scores - mn) / (mx - mn + 1e-9)


def isolation_forest() -> IsolationFraudWrapper:
    return IsolationFraudWrapper("Isolation Forest",
                                 IsolationForest(**ISOLATION_FOREST_PARAMS))


# ── Model registry ───────────────────────────────────────────

def get_all_models() -> list:
    """Return all supervised + unsupervised models."""
    return [
        logistic_regression(),
        random_forest(),
        xgboost_model(),
        lightgbm_model(),
        neural_network(),
        isolation_forest(),
    ]


def get_supervised_models() -> list:
    return [
        logistic_regression(),
        random_forest(),
        xgboost_model(),
        lightgbm_model(),
        neural_network(),
    ]


# ── Threshold optimisation ───────────────────────────────────

def find_best_threshold(model: FraudModel,
                        X_val,
                        y_val,
                        metric: str = "f1") -> float:
    """
    Search thresholds [0.05 … 0.95] and return the one that
    maximises the chosen metric on the validation set.
    """
    from sklearn.metrics import f1_score, precision_score, recall_score

    metric_fn = {
        "f1":        lambda y, p: f1_score(y, p, zero_division=0),
        "precision": lambda y, p: precision_score(y, p, zero_division=0),
        "recall":    lambda y, p: recall_score(y, p, zero_division=0),
    }[metric]

    proba   = model.predict_proba(X_val)
    thresholds  = np.arange(0.05, 0.96, 0.01)
    scores      = [metric_fn(y_val, (proba >= t).astype(int)) for t in thresholds]
    best_t      = thresholds[np.argmax(scores)]
    best_score  = max(scores)

    print(f"[{model.name}] Best threshold ({metric}={best_score:.4f}): {best_t:.2f}")
    return float(best_t)


if __name__ == "__main__":
    print("Available models:")
    for m in get_all_models():
        print(f"  • {m.name}")
