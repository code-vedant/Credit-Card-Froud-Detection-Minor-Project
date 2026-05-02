# ============================================================
#  predictor.py — FINAL FIX (matches training pipeline)
# ============================================================

import numpy as np
import pandas as pd
import joblib, os
from datetime import datetime

from config import MODEL_DIR, DECISION_THRESHOLD
from preprocessing import engineer_features, FraudScaler


RISK_LEVELS = {
    (0.00, 0.30): ("🟢 LOW", "Transaction appears legitimate."),
    (0.30, 0.60): ("🟡 MEDIUM", "Manual review recommended."),
    (0.60, 0.80): ("🟠 HIGH", "High fraud probability."),
    (0.80, 1.01): ("🔴 CRITICAL", "Very likely fraudulent."),
}


def get_risk(score):
    for (lo, hi), (level, msg) in RISK_LEVELS.items():
        if lo <= score < hi:
            return level, msg
    return "UNKNOWN", ""


class FraudPredictor:

    def __init__(self, model_name="XGBoost", threshold=DECISION_THRESHOLD):
        self.model_name = model_name
        self.threshold = threshold
        self.model = None
        self.scaler = FraudScaler()
        self.expected_features = None
        self._load()

    def _load(self):
        path = os.path.join(
            MODEL_DIR,
            f"{self.model_name.lower().replace(' ', '_')}.pkl"
        )

        if not os.path.exists(path):
            raise FileNotFoundError("Run main.py first to train model")

        self.model = joblib.load(path)
        self.scaler.load()

        # 🔥 CRITICAL: get training schema
        if hasattr(self.model, "feature_names_in_"):
            self.expected_features = list(self.model.feature_names_in_)

        print("Loaded model:", self.model_name)
        print("Expected features:", len(self.expected_features))

    def predict(self, transaction, verbose=True):

        df = pd.DataFrame([transaction])

        # 🔥 MUST MATCH TRAINING EXACTLY
        df = engineer_features(df)

        # 🚨 HARD CHECK (no silent failure)
        missing = [c for c in self.expected_features if c not in df.columns]

        if missing:
            raise ValueError(
                f"\n❌ Feature engineering mismatch!\n"
                f"Missing features: {missing}\n\n"
                f"👉 Your engineer_features() is inconsistent with training.\n"
                f"👉 Re-check preprocessing.py or retrain model.\n"
            )

        # ✅ enforce exact order
        df = df[self.expected_features]

        # scale
        df_sc = self.scaler.transform(df)

        # predict
        if hasattr(self.model, "predict_proba"):
            score = float(self.model.predict_proba(df_sc)[:, 1][0])
        else:
            raw = self.model.score_samples(df_sc.values)
            score = float((-raw - (-raw).min()) / ((-raw).max() - (-raw).min() + 1e-9))

        prediction = int(score >= self.threshold)
        level, msg = get_risk(score)

        result = {
            "score": round(score, 6),
            "prediction": prediction,
            "risk_level": level,
            "risk_message": msg,
            "timestamp": datetime.utcnow().isoformat() + "Z",
        }

        if verbose:
            print(result)

        return result