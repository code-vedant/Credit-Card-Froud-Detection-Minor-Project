# ============================================================
#  main.py — Orchestrates the full fraud-detection pipeline
#
#  Usage:
#      python main.py                 # full run (all models)
#      python main.py --quick        # LR + RF only (fast demo)
#      python main.py --threshold    # enable threshold tuning
# ============================================================

import argparse, os, sys, warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

from config import RANDOM_STATE, DECISION_THRESHOLD
from data_generator import generate_dataset, load_dataset
from preprocessing import prepare_data
from models import (
    get_all_models, get_supervised_models,
    find_best_threshold, IsolationFraudWrapper,
)
from evaluation import (
    evaluate_model,
    plot_confusion_matrix,
    plot_roc_curves,
    plot_pr_curves,
    plot_feature_importance,
    plot_score_distribution,
    plot_metrics_comparison,
    save_metrics_report,
)


BANNER = """
╔══════════════════════════════════════════════════════════╗
║        CREDIT CARD FRAUD DETECTION SYSTEM                ║
║        Machine Learning Pipeline  v1.0                   ║
╚══════════════════════════════════════════════════════════╝
"""


def parse_args():
    p = argparse.ArgumentParser(description="Fraud Detection Pipeline")
    p.add_argument("--quick",     action="store_true",
                   help="Run only LR + RF (faster demo)")
    p.add_argument("--threshold", action="store_true",
                   help="Tune decision thresholds on validation set")
    p.add_argument("--n-samples", type=int, default=100_000,
                   help="Number of transactions to generate (default: 100,000)")
    p.add_argument("--sampling",  type=str, default="SMOTE",
                   choices=["SMOTE", "ADASYN", "UNDERSAMPLING", "COMBINED", "NONE"],
                   help="Class balancing strategy")
    return p.parse_args()


def main():
    print(BANNER)
    args = parse_args()

    # ── 1. Data ───────────────────────────────────────────────
    print("\n[Step 1/5] Loading / generating dataset …")
    df = generate_dataset(n_samples=args.n_samples, save=True)

    class_dist = df["Class"].value_counts()
    print(f"\n  Class distribution:\n"
          f"    Legitimate transactions : {class_dist[0]:>8,}\n"
          f"    Fraudulent transactions : {class_dist[1]:>8,}\n"
          f"    Fraud rate             : {class_dist[1]/len(df)*100:.4f}%")

    # ── 2. Preprocessing ──────────────────────────────────────
    print("\n[Step 2/5] Preprocessing …")
    (X_train, X_val, X_test,
     y_train, y_val, y_test,
     feature_names, scaler) = prepare_data(df, sampling=args.sampling)

    # ── 3. Build model list ───────────────────────────────────
    print("\n[Step 3/5] Building models …")
    if args.quick:
        from models import logistic_regression, random_forest
        model_list = [logistic_regression(), random_forest()]
        print("  Quick mode: Logistic Regression + Random Forest only.")
    else:
        model_list = get_all_models()
        print(f"  Full mode: {len(model_list)} models.")

    # ── 4. Train & (optionally) tune thresholds ───────────────
    print("\n[Step 4/5] Training …")
    trained        = []
    best_thresholds = {}

    for model in model_list:
        print(f"\n  ▶ {model.name}")

        # Isolation Forest is unsupervised
        if isinstance(model, IsolationFraudWrapper):
            model.fit(X_train)
        else:
            model.fit(X_train, y_train)

        # Threshold tuning on validation set
        if args.threshold and not isinstance(model, IsolationFraudWrapper):
            t = find_best_threshold(model, X_val, y_val, metric="f1")
        else:
            t = DECISION_THRESHOLD

        best_thresholds[model.name] = t
        model.save()
        trained.append((model, t))

    # ── 5. Evaluate on test set ───────────────────────────────
    print("\n\n[Step 5/5] Evaluation on held-out test set …")
    all_metrics = []

    for model, threshold in trained:
        metrics = evaluate_model(model, X_test, y_test,
                                 threshold=threshold, verbose=True)
        all_metrics.append(metrics)

        # Per-model plots
        plot_confusion_matrix(model, X_test, y_test, threshold)
        plot_score_distribution(model, X_test, y_test)

        if not isinstance(model, IsolationFraudWrapper):
            plot_feature_importance(model, feature_names)

    # ── Comparative plots ─────────────────────────────────────
    print("\n  Generating comparative plots …")
    plot_roc_curves(trained, X_test, y_test)
    plot_pr_curves(trained, X_test, y_test)
    plot_metrics_comparison(all_metrics)

    # ── Save report ───────────────────────────────────────────
    save_metrics_report(all_metrics)

    # ── Summary table ─────────────────────────────────────────
    print("\n" + "="*60)
    print("  FINAL RESULTS SUMMARY")
    print("="*60)
    df_res = pd.DataFrame(all_metrics)[
        ["model", "f1", "roc_auc", "pr_auc", "precision", "recall"]
    ].sort_values("pr_auc", ascending=False)
    print(df_res.to_string(index=False, float_format="{:.4f}".format))

    best = df_res.iloc[0]
    print(f"\n🏆 Best model by PR-AUC : {best['model']}  (PR-AUC = {best['pr_auc']:.4f})")
    print("\n  All plots saved to  : reports/plots/")
    print("  Metrics JSON/CSV    : reports/")
    print("  Trained models      : models/")


if __name__ == "__main__":
    main()
