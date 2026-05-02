# ============================================================
#  evaluation.py — Metrics, plots, and comparison reports
# ============================================================

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import os, json
from sklearn.metrics import (
    confusion_matrix, classification_report,
    roc_auc_score, average_precision_score,
    roc_curve, precision_recall_curve,
    f1_score, precision_score, recall_score,
    matthews_corrcoef, balanced_accuracy_score,
)

from config import PLOT_DIR, REPORT_DIR, DECISION_THRESHOLD

# ── Style ────────────────────────────────────────────────────
plt.style.use("seaborn-v0_8-darkgrid")
PALETTE = ["#2563EB", "#DC2626", "#16A34A", "#D97706", "#7C3AED", "#0891B2"]
sns.set_palette(PALETTE)


# ── Per-model metrics ─────────────────────────────────────────

def evaluate_model(model,
                   X_test,
                   y_test,
                   threshold: float = DECISION_THRESHOLD,
                   verbose: bool = True) -> dict:
    """Compute a full suite of classification metrics."""
    y_pred  = model.predict(X_test, threshold=threshold)
    y_proba = model.predict_proba(X_test)

    metrics = {
        "model"             : model.name,
        "threshold"         : threshold,
        "accuracy"          : balanced_accuracy_score(y_test, y_pred),
        "precision"         : precision_score(y_test, y_pred, zero_division=0),
        "recall"            : recall_score(y_test, y_pred, zero_division=0),
        "f1"                : f1_score(y_test, y_pred, zero_division=0),
        "roc_auc"           : roc_auc_score(y_test, y_proba),
        "pr_auc"            : average_precision_score(y_test, y_proba),
        "mcc"               : matthews_corrcoef(y_test, y_pred),
        "train_time_s"      : getattr(model, "train_time", None),
    }

    if verbose:
        _print_metrics(metrics, y_test, y_pred)

    return metrics


def _print_metrics(m: dict, y_test, y_pred):
    sep = "─" * 50
    print(f"\n{sep}")
    print(f"  {m['model']}")
    print(sep)
    print(f"  Balanced Accuracy : {m['accuracy']:.4f}")
    print(f"  Precision         : {m['precision']:.4f}")
    print(f"  Recall            : {m['recall']:.4f}")
    print(f"  F1 Score          : {m['f1']:.4f}")
    print(f"  ROC-AUC           : {m['roc_auc']:.4f}")
    print(f"  PR-AUC            : {m['pr_auc']:.4f}")
    print(f"  MCC               : {m['mcc']:.4f}")
    if m["train_time_s"]:
        print(f"  Training Time     : {m['train_time_s']:.1f}s")
    print()
    print(classification_report(y_test, y_pred,
                                 target_names=["Legit", "Fraud"],
                                 zero_division=0))


# ── Plot helpers ─────────────────────────────────────────────

def _savefig(name: str):
    path = os.path.join(PLOT_DIR, name)
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [Plot] Saved → {path}")


# ── Confusion Matrix ─────────────────────────────────────────

def plot_confusion_matrix(model, X_test, y_test,
                          threshold: float = DECISION_THRESHOLD):
    y_pred = model.predict(X_test, threshold=threshold)
    cm     = confusion_matrix(y_test, y_pred)

    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Legit", "Fraud"],
                yticklabels=["Legit", "Fraud"],
                ax=ax, linewidths=0.5, linecolor="white")
    ax.set_title(f"Confusion Matrix — {model.name}", fontsize=13, pad=12)
    ax.set_ylabel("Actual",    fontsize=11)
    ax.set_xlabel("Predicted", fontsize=11)
    _savefig(f"cm_{model.name.lower().replace(' ', '_')}.png")
    return cm


# ── ROC curves ───────────────────────────────────────────────

def plot_roc_curves(models_results: list, X_test, y_test):
    """
    models_results : list of (FraudModel, float threshold)
    """
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot([0, 1], [0, 1], "k--", lw=0.8, label="Random (AUC=0.50)")

    for (model, _), color in zip(models_results, PALETTE):
        fpr, tpr, _ = roc_curve(y_test, model.predict_proba(X_test))
        auc         = roc_auc_score(y_test, model.predict_proba(X_test))
        ax.plot(fpr, tpr, lw=2, color=color, label=f"{model.name} (AUC={auc:.3f})")

    ax.set_title("ROC Curves — All Models", fontsize=14, pad=12)
    ax.set_xlabel("False Positive Rate", fontsize=11)
    ax.set_ylabel("True Positive Rate",  fontsize=11)
    ax.legend(loc="lower right", fontsize=9)
    ax.set_xlim([-0.01, 1.0])
    ax.set_ylim([0.0, 1.02])
    _savefig("roc_curves.png")


# ── Precision-Recall curves ──────────────────────────────────

def plot_pr_curves(models_results: list, X_test, y_test):
    fig, ax = plt.subplots(figsize=(7, 6))
    baseline = y_test.sum() / len(y_test)
    ax.axhline(y=baseline, color="k", linestyle="--", lw=0.8,
               label=f"Random (AP={baseline:.4f})")

    for (model, _), color in zip(models_results, PALETTE):
        prec, rec, _ = precision_recall_curve(y_test, model.predict_proba(X_test))
        ap           = average_precision_score(y_test, model.predict_proba(X_test))
        ax.plot(rec, prec, lw=2, color=color, label=f"{model.name} (AP={ap:.3f})")

    ax.set_title("Precision-Recall Curves — All Models", fontsize=14, pad=12)
    ax.set_xlabel("Recall",    fontsize=11)
    ax.set_ylabel("Precision", fontsize=11)
    ax.legend(loc="upper right", fontsize=9)
    _savefig("pr_curves.png")


# ── Feature Importance ───────────────────────────────────────

def plot_feature_importance(model, feature_names: list, top_n: int = 20):
    est = model.estimator
    if hasattr(est, "feature_importances_"):
        importances = est.feature_importances_
    elif hasattr(est, "coef_"):
        importances = np.abs(est.coef_[0])
    else:
        print(f"[Evaluation] {model.name} has no feature importances.")
        return

    idx     = np.argsort(importances)[::-1][:top_n]
    top_imp = importances[idx]
    top_fts = [feature_names[i] for i in idx]

    fig, ax = plt.subplots(figsize=(8, 6))
    bars = ax.barh(top_fts[::-1], top_imp[::-1], color=PALETTE[0], edgecolor="white")
    ax.set_title(f"Top {top_n} Feature Importances — {model.name}", fontsize=13)
    ax.set_xlabel("Importance", fontsize=11)
    for bar in bars:
        w = bar.get_width()
        ax.text(w * 1.005, bar.get_y() + bar.get_height() / 2,
                f"{w:.4f}", va="center", fontsize=8)
    plt.tight_layout()
    _savefig(f"feature_importance_{model.name.lower().replace(' ', '_')}.png")


# ── Score distribution ───────────────────────────────────────

def plot_score_distribution(model, X_test, y_test):
    scores = model.predict_proba(X_test)
    df     = pd.DataFrame({"score": scores, "label": y_test})

    fig, ax = plt.subplots(figsize=(8, 5))
    for label, color, name in [(0, PALETTE[0], "Legit"), (1, PALETTE[1], "Fraud")]:
        subset = df[df["label"] == label]["score"]
        ax.hist(subset, bins=80, alpha=0.6, color=color, label=name, density=True)

    ax.axvline(x=DECISION_THRESHOLD, color="black", linestyle="--",
               lw=1.5, label=f"Threshold ({DECISION_THRESHOLD})")
    ax.set_title(f"Score Distribution — {model.name}", fontsize=13)
    ax.set_xlabel("Predicted Fraud Probability", fontsize=11)
    ax.set_ylabel("Density", fontsize=11)
    ax.legend(fontsize=10)
    _savefig(f"score_dist_{model.name.lower().replace(' ', '_')}.png")


# ── Metric comparison bar chart ──────────────────────────────

def plot_metrics_comparison(all_metrics: list[dict]):
    df   = pd.DataFrame(all_metrics)
    cols = ["precision", "recall", "f1", "roc_auc", "pr_auc"]
    df_m = df.set_index("model")[cols]

    fig, ax = plt.subplots(figsize=(12, 6))
    x     = np.arange(len(df_m))
    width = 0.15
    for i, (col, color) in enumerate(zip(cols, PALETTE)):
        ax.bar(x + i * width, df_m[col], width, label=col.upper().replace("_", "-"),
               color=color, alpha=0.85, edgecolor="white")

    ax.set_xticks(x + width * 2)
    ax.set_xticklabels(df_m.index, rotation=15, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_title("Model Comparison — Key Metrics", fontsize=14, pad=12)
    ax.legend(loc="upper right", fontsize=9)
    ax.set_ylabel("Score", fontsize=11)
    plt.tight_layout()
    _savefig("model_comparison.png")


# ── Save JSON report ─────────────────────────────────────────

def save_metrics_report(all_metrics: list[dict]):
    path = os.path.join(REPORT_DIR, "metrics_report.json")
    with open(path, "w") as f:
        json.dump(all_metrics, f, indent=2, default=str)
    print(f"\n[Evaluation] Full metrics report saved → {path}")

    # Also save as CSV for easy Excel viewing
    df   = pd.DataFrame(all_metrics)
    csv  = os.path.join(REPORT_DIR, "metrics_report.csv")
    df.to_csv(csv, index=False, float_format="%.4f")
    print(f"[Evaluation] CSV report saved → {csv}")


if __name__ == "__main__":
    print("Evaluation module loaded. Run main.py for full pipeline.")
