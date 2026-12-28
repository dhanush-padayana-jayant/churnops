"""Figures for the trained model."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.inspection import permutation_importance
from sklearn.metrics import precision_recall_curve, roc_curve

from .data import FEATURES, TARGET
from .modeling import COST_FN, COST_FP, expected_cost


def evaluation_figure(y, p, thr, auc, out):
    fig, ax = plt.subplots(2, 2, figsize=(11, 8.5))
    fpr, tpr, _ = roc_curve(y, p)
    ax[0, 0].plot(fpr, tpr); ax[0, 0].plot([0, 1], [0, 1], "k:")
    ax[0, 0].set(title=f"ROC curve (AUC {auc:.3f})", xlabel="False positive rate", ylabel="True positive rate")
    pr, rc, _ = precision_recall_curve(y, p)
    ax[0, 1].plot(rc, pr); ax[0, 1].axhline(y.mean(), color="k", ls=":", label="churn rate")
    ax[0, 1].set(title="Precision-recall curve", xlabel="Recall", ylabel="Precision"); ax[0, 1].legend()
    frac, mean_p = calibration_curve(y, p, n_bins=10, strategy="quantile")
    ax[1, 0].plot(mean_p, frac, "o-"); ax[1, 0].plot([0, 1], [0, 1], "k:")
    ax[1, 0].set(title="Calibration (test set)", xlabel="Predicted probability", ylabel="Observed churn rate")
    grid = np.linspace(0.02, 0.9, 89)
    costs = [expected_cost(y, p, t) for t in grid]
    ax[1, 1].plot(grid, costs); ax[1, 1].axvline(thr, color="r", ls="--", label=f"chosen threshold {thr:.2f}")
    ax[1, 1].set(title=f"Cost vs threshold (FN={COST_FN:.0f}, FP={COST_FP:.0f})", xlabel="Threshold", ylabel="Total cost")
    ax[1, 1].legend()
    plt.tight_layout(); plt.savefig(Path(out) / "evaluation.png", dpi=120); plt.close()


def gains_figure(y, p, out):
    order = np.argsort(-p)
    cum = np.cumsum(y[order]) / y.sum()
    x = np.arange(1, len(y) + 1) / len(y)
    plt.figure(figsize=(6, 4.5))
    plt.plot(x, cum, label="model"); plt.plot([0, 1], [0, 1], "k:", label="random")
    plt.xlabel("Share of customers contacted (highest risk first)"); plt.ylabel("Share of churners reached")
    plt.title("Cumulative gains (test set)"); plt.legend(); plt.grid(alpha=0.3)
    top20 = float(cum[int(0.2 * len(y)) - 1])
    plt.tight_layout(); plt.savefig(Path(out) / "gains.png", dpi=120); plt.close()
    return top20


def importance_figure(model, test_df, out, seed=0):
    r = permutation_importance(model, test_df[FEATURES], test_df[TARGET], scoring="roc_auc",
                               n_repeats=8, random_state=seed)
    order = np.argsort(r.importances_mean)
    plt.figure(figsize=(7, 4.5))
    plt.barh(np.array(FEATURES)[order], r.importances_mean[order], xerr=r.importances_std[order])
    plt.xlabel("Drop in test AUC when shuffled"); plt.title("Permutation feature importance")
    plt.tight_layout(); plt.savefig(Path(out) / "feature_importance.png", dpi=120); plt.close()
    return {FEATURES[i]: round(float(r.importances_mean[i]), 4) for i in order[::-1]}


def drift_figure(report, out):
    colors = report.status.map({"stable": "tab:green", "moderate": "tab:orange", "SIGNIFICANT": "tab:red"})
    plt.figure(figsize=(7, 4.5))
    plt.barh(report.feature[::-1], report.psi[::-1], color=colors[::-1])
    plt.axvline(0.1, color="gray", ls=":"); plt.axvline(0.25, color="gray", ls="--")
    plt.xlabel("PSI (dotted 0.1, dashed 0.25)"); plt.title("Drift: training data vs shifted population")
    plt.tight_layout(); plt.savefig(Path(out) / "drift.png", dpi=120); plt.close()
