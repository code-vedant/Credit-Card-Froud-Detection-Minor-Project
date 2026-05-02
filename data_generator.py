# ============================================================
#  data_generator.py — Synthetic credit-card transaction data
#  Mirrors the statistical properties of the Kaggle dataset.
# ============================================================

import numpy as np
import pandas as pd
import os
from config import (
    DATA_DIR, N_SAMPLES, FRAUD_RATIO, RANDOM_STATE,
    PCA_FEATURES, AMOUNT_FEATURE, TIME_FEATURE, TARGET,
)


def generate_dataset(n_samples: int = N_SAMPLES,
                     fraud_ratio: float = FRAUD_RATIO,
                     seed: int = RANDOM_STATE,
                     save: bool = True) -> pd.DataFrame:
    """
    Generate a synthetic credit-card dataset that closely mirrors
    the Kaggle 'creditcard.csv' distribution.

    Class 0 (legitimate) : ~99.8 % of transactions
    Class 1 (fraud)       : ~0.17 % of transactions

    V1-V28  : PCA components (multivariate Gaussian, different
              means/covariances for fraud vs legitimate)
    Amount  : Log-normal (right-skewed), fraud tends to be smaller
    Time    : Uniform over 48 h period
    Class   : Binary label
    """
    rng = np.random.default_rng(seed)

    n_fraud = max(1, int(n_samples * fraud_ratio))
    n_legit = n_samples - n_fraud

    # ── Legitimate transactions ──────────────────────────────
    # V1-V28: zero-centred with unit variance (after PCA)
    legit_v = rng.standard_normal((n_legit, 28))

    # Amount: log-normal, mean ~88, std ~250
    legit_amount = rng.lognormal(mean=4.0, sigma=1.3, size=n_legit)
    legit_amount = np.clip(legit_amount, 0.01, 25_000)

    # ── Fraudulent transactions ──────────────────────────────
    # Fraud has shifted means on several components
    fraud_shift = np.zeros(28)
    fraud_shift[[0, 1, 2, 3, 4, 6, 9, 10, 11, 13, 14]] = [
        -3.0, 2.5, -2.8, 2.0, -2.0, -1.8, 1.5, -2.2, 1.8, -1.5, 2.0
    ]

    fraud_v = rng.standard_normal((n_fraud, 28)) + fraud_shift

    # Fraud amounts: typically smaller (mean ~122, but left-skewed)
    fraud_amount = rng.lognormal(mean=3.5, sigma=1.5, size=n_fraud)
    fraud_amount = np.clip(fraud_amount, 0.01, 2_000)

    # ── Time (seconds elapsed) ───────────────────────────────
    time_legit = rng.uniform(0, 172_800, n_legit)   # 48 h window
    time_fraud = rng.uniform(0, 172_800, n_fraud)

    # ── Assemble DataFrames ──────────────────────────────────
    legit_df = pd.DataFrame(legit_v, columns=PCA_FEATURES)
    legit_df[AMOUNT_FEATURE] = legit_amount
    legit_df[TIME_FEATURE]   = time_legit
    legit_df[TARGET]         = 0

    fraud_df = pd.DataFrame(fraud_v, columns=PCA_FEATURES)
    fraud_df[AMOUNT_FEATURE] = fraud_amount
    fraud_df[TIME_FEATURE]   = time_fraud
    fraud_df[TARGET]         = 1

    df = pd.concat([legit_df, fraud_df], ignore_index=True)
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)

    # ── Reorder columns to match Kaggle format ───────────────
    col_order = [TIME_FEATURE] + PCA_FEATURES + [AMOUNT_FEATURE, TARGET]
    df = df[col_order]

    if save:
        path = os.path.join(DATA_DIR, "creditcard.csv")
        df.to_csv(path, index=False)
        print(f"[DataGenerator] Saved {len(df):,} rows → {path}")
        print(f"  Legitimate : {n_legit:,}  ({100*(1-fraud_ratio):.2f}%)")
        print(f"  Fraud      : {n_fraud:,}  ({100*fraud_ratio:.4f}%)")

    return df


def load_dataset(path: str = None) -> pd.DataFrame:
    """Load existing CSV or generate fresh one."""
    if path is None:
        path = os.path.join(DATA_DIR, "creditcard.csv")

    if os.path.exists(path):
        df = pd.read_csv(path)
        print(f"[DataGenerator] Loaded {len(df):,} rows from {path}")
    else:
        print("[DataGenerator] No existing dataset found – generating…")
        df = generate_dataset(save=True)

    return df


if __name__ == "__main__":
    df = generate_dataset()
    print(df.head())
    print("\nClass distribution:")
    print(df[TARGET].value_counts())
