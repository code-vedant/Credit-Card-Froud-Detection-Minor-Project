# ============================================================
#  preprocessing.py — Feature engineering & class balancing
# ============================================================

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
from imblearn.over_sampling import SMOTE, ADASYN
from imblearn.under_sampling import RandomUnderSampler
from imblearn.combine import SMOTETomek
import warnings, joblib, os

from config import (
    RANDOM_STATE, TEST_SIZE, VAL_SIZE,
    PCA_FEATURES, AMOUNT_FEATURE, TIME_FEATURE, TARGET,
    ALL_FEATURES, SAMPLING_STRATEGY, MODEL_DIR,
)

warnings.filterwarnings("ignore")


# ── Feature Engineering ──────────────────────────────────────

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add derived features on top of raw PCA components."""
    df = df.copy()

    # Scaled amount & time (avoid leaking scaler across splits – done later)
    df["log_amount"]    = np.log1p(df[AMOUNT_FEATURE])
    df["hour_of_day"]   = (df[TIME_FEATURE] // 3600) % 24
    df["is_night"]      = df["hour_of_day"].apply(lambda h: 1 if h < 6 or h >= 22 else 0)

    # Interaction: high-magnitude PCA components known to differ between classes
    df["v1_v2_interact"]  = df["V1"] * df["V2"]
    df["v3_v4_interact"]  = df["V3"] * df["V4"]
    df["v14_v17_interact"] = df["V14"] * df["V17"]

    # L2 norm of all PCA features (overall "distance" in PCA space)
    df["pca_norm"] = np.linalg.norm(df[PCA_FEATURES].values, axis=1)

    return df


def get_feature_columns(df: pd.DataFrame) -> list:
    """Return all feature columns (everything except TARGET)."""
    return [c for c in df.columns if c != TARGET]


# ── Scaling ──────────────────────────────────────────────────

class FraudScaler:
    """RobustScaler fitted on training data only."""

    def __init__(self):
        self.scaler = RobustScaler()
        self._fitted = False

    def fit_transform(self, X: pd.DataFrame) -> pd.DataFrame:
        scaled = self.scaler.fit_transform(X)
        self._fitted = True
        return pd.DataFrame(scaled, columns=X.columns, index=X.index)

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        assert self._fitted, "Call fit_transform first."
        scaled = self.scaler.transform(X)
        return pd.DataFrame(scaled, columns=X.columns, index=X.index)

    def save(self, name="scaler.pkl"):
        joblib.dump(self.scaler, os.path.join(MODEL_DIR, name))

    def load(self, name="scaler.pkl"):
        self.scaler  = joblib.load(os.path.join(MODEL_DIR, name))
        self._fitted = True
        return self


# ── Class Balancing ──────────────────────────────────────────

def apply_sampling(X_train: np.ndarray,
                   y_train: np.ndarray,
                   strategy: str = SAMPLING_STRATEGY):
    """
    Balance class distribution using the chosen strategy.

    Strategies
    ----------
    SMOTE        – synthetic minority over-sampling
    ADASYN       – adaptive synthetic sampling
    UNDERSAMPLING – random majority under-sampling
    COMBINED     – SMOTE + Tomek link cleaning
    NONE         – no resampling
    """
    print(f"[Preprocessing] Applying {strategy} sampling …")
    before = np.bincount(y_train.astype(int))
    print(f"  Before → legit: {before[0]:,}  fraud: {before[1]:,}")

    strategy = strategy.upper()
    if strategy == "SMOTE":
        sampler = SMOTE(random_state=RANDOM_STATE, k_neighbors=5)
    elif strategy == "ADASYN":
        sampler = ADASYN(random_state=RANDOM_STATE)
    elif strategy == "UNDERSAMPLING":
        sampler = RandomUnderSampler(random_state=RANDOM_STATE)
    elif strategy == "COMBINED":
        sampler = SMOTETomek(random_state=RANDOM_STATE)
    elif strategy == "NONE":
        return X_train, y_train
    else:
        raise ValueError(f"Unknown sampling strategy: {strategy}")

    X_res, y_res = sampler.fit_resample(X_train, y_train)
    after = np.bincount(y_res.astype(int))
    print(f"  After  → legit: {after[0]:,}  fraud: {after[1]:,}")
    return X_res, y_res


# ── Main Pipeline ────────────────────────────────────────────

def prepare_data(df: pd.DataFrame,
                 sampling: str = SAMPLING_STRATEGY,
                 apply_engineering: bool = True):
    """
    Full preprocessing pipeline.

    Returns
    -------
    X_train, X_val, X_test : pd.DataFrame  (scaled)
    y_train, y_val, y_test : pd.Series / np.ndarray
    feature_names          : list[str]
    scaler                 : FraudScaler
    """
    print("\n" + "="*55)
    print("  PREPROCESSING PIPELINE")
    print("="*55)

    # 1. Feature engineering
    if apply_engineering:
        df = engineer_features(df)
        print("[Preprocessing] Feature engineering done.")

    feature_cols = get_feature_columns(df)
    X = df[feature_cols]
    y = df[TARGET]

    print(f"[Preprocessing] Total features : {len(feature_cols)}")
    print(f"[Preprocessing] Total samples  : {len(X):,}")

    # 2. Train / test split (stratified)
    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    # 3. Train / validation split
    val_frac = VAL_SIZE / (1 - TEST_SIZE)
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval,
        test_size=val_frac,
        stratify=y_trainval,
        random_state=RANDOM_STATE,
    )

    print(f"[Preprocessing] Train : {len(X_train):,}")
    print(f"[Preprocessing] Val   : {len(X_val):,}")
    print(f"[Preprocessing] Test  : {len(X_test):,}")

    # 4. Scale
    scaler = FraudScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_val_sc   = scaler.transform(X_val)
    X_test_sc  = scaler.transform(X_test)
    scaler.save()
    print("[Preprocessing] Scaling applied (RobustScaler).")

    # 5. Class balancing (training set only)
    X_train_res, y_train_res = apply_sampling(
        X_train_sc.values, y_train.values, strategy=sampling
    )

    return (X_train_res, X_val_sc, X_test_sc,
            y_train_res, y_val.values, y_test.values,
            feature_cols, scaler)


if __name__ == "__main__":
    from data_generator import generate_dataset
    df = generate_dataset(n_samples=50_000)
    out = prepare_data(df)
    print("\n[DONE] Shapes:")
    print(f"  X_train : {out[0].shape}")
    print(f"  X_val   : {out[1].shape}")
    print(f"  X_test  : {out[2].shape}")
