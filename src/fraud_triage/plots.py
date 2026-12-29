"""Figures for the README, the notebook and the model card."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

from fraud_triage.config import COST_RATIO, FIGURES_DIR
from fraud_triage.metrics import THRESHOLDS, cost_curve, pick_threshold, reliability_table
from fraud_triage.validation import MAIN_MODELS, score_folds

COLORS = {"logreg": "#257de0", "network": "#f47230", "rule": "#00b894", "dummy": "#999999"}
NAMES = {
    "dummy": "Dummy (no skill)",
    "rule": "Two-feature rule",
    "logreg": "Logistic regression",
    "network": "Neural network",
}
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
STYLE = {
    "figure.dpi": 150,
    "font.size": 10,
    "text.color": INK,
    "axes.labelcolor": MUTED,
    "axes.edgecolor": "#c2c2c2",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titlelocation": "left",
    "axes.titlesize": 11,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": GRID,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "lines.linewidth": 2,
    "legend.frameon": False,
}
RING = {"markeredgecolor": "white", "markeredgewidth": 1.5}


def plot_pr_auc(folds: pd.DataFrame) -> plt.Figure:
    """PR-AUC of every fold, and the mean of each model."""
    figure, axis = plt.subplots(figsize=(7, 3.2))
    rng = np.random.default_rng(0)
    for position, model in enumerate(reversed(MAIN_MODELS)):
        values = folds.loc[folds["model"] == model, "pr_auc"].to_numpy()
        jitter = position + rng.uniform(-0.16, 0.16, len(values))
        axis.plot(values, jitter, "o", color=COLORS[model], alpha=0.35, markersize=5, mew=0)
        axis.plot(values.mean(), position, "o", color=COLORS[model], markersize=11, **RING)
        axis.annotate(
            f"{values.mean():.2f}",
            (values.mean(), position),
            xytext=(0, 13),
            textcoords="offset points",
            ha="center",
        )
    axis.set_yticks(range(len(MAIN_MODELS)), [NAMES[name] for name in reversed(MAIN_MODELS)])
    axis.tick_params(axis="y", labelcolor=INK, length=0)
    axis.grid(axis="y", visible=False)
    axis.set(xlim=(0, 1), ylim=(-0.5, len(MAIN_MODELS) - 0.4), xlabel="PR-AUC")
    axis.set_title("PR-AUC in 5x5 cross-validation (small dots: folds, large dots: means)")
    return figure


def plot_pr_curves(oof: pd.DataFrame) -> plt.Figure:
    """Precision-recall curves of the first repeat, with the rule as a single point."""
    figure, axis = plt.subplots(figsize=(6, 4.4))
    first = oof[oof["repeat"] == 0]
    for model in ("logreg", "network"):
        part = first[first["model"] == model]
        precision, recall, _ = precision_recall_curve(part["y"], part["score"])
        axis.plot(recall[:-1], precision[:-1], color=COLORS[model], label=NAMES[model])
    rule = first[first["model"] == "rule"]
    flagged = rule["score"] >= 0.5
    hits = (flagged & (rule["y"] == 1)).sum()
    axis.plot(
        hits / rule["y"].sum(),
        hits / flagged.sum(),
        "o",
        color=COLORS["rule"],
        markersize=11,
        label=NAMES["rule"],
        **RING,
    )
    base_rate = rule["y"].mean()
    axis.axhline(base_rate, color=MUTED, linewidth=1.5, linestyle=(0, (4, 3)))
    axis.annotate(f"Fraud rate: {base_rate:.0%}", (0.01, base_rate + 0.02), color=MUTED)
    axis.set(xlim=(0, 1), ylim=(0, 1.02), xlabel="Recall", ylabel="Precision")
    axis.set_title("Precision and recall, out-of-fold predictions (first repeat)")
    axis.legend(loc="lower left", bbox_to_anchor=(0, 0.3))
    return figure


def plot_calibration(oof: pd.DataFrame) -> plt.Figure:
    """Reliability curves with and without class weights."""
    figure, axes = plt.subplots(1, 2, figsize=(9, 4.2), sharey=True, layout="constrained")
    for axis, model in zip(axes, ("logreg", "network"), strict=True):
        axis.plot([0, 1], [0, 1], color=MUTED, linewidth=1.5, linestyle=(0, (4, 3)))
        for name, color, label in (
            (f"{model}_weighted", "#999999", "With class weights"),
            (model, COLORS[model], "Without class weights"),
        ):
            part = oof[oof["model"] == name]
            table = reliability_table(part["y"], part["score"])
            axis.plot(
                table["predicted"], table["observed"], "o-", color=color, markersize=8, label=label
            )
        axis.set(xlim=(0, 1), ylim=(0, 1), xlabel="Predicted probability", title=NAMES[model])
        axis.legend(loc="upper left")
    axes[0].set_ylabel("Observed fraud rate")
    figure.suptitle(
        "With class weights, both models overestimate fraud (dashed: perfect calibration)",
        x=0.01,
        ha="left",
    )
    return figure


def plot_ablation(folds: pd.DataFrame) -> plt.Figure:
    """Mean PR-AUC and standard deviation for three feature sets."""
    figure, axis = plt.subplots(figsize=(7, 3.2))
    feature_sets = {"": "All 10 features", "_two_features": "Severity + hobby only"}
    feature_sets["_no_hobbies"] = "Without hobby (9)"
    for offset, model in ((0.13, "logreg"), (-0.13, "network")):
        for position, suffix in enumerate(reversed(feature_sets)):
            values = folds.loc[folds["model"] == model + suffix, "pr_auc"]
            axis.errorbar(
                values.mean(),
                position + offset,
                xerr=values.std(),
                fmt="o",
                color=COLORS[model],
                markersize=9,
                label=NAMES[model] if position == 0 else None,
            )
    axis.set_yticks(range(3), list(reversed(feature_sets.values())))
    axis.tick_params(axis="y", labelcolor=INK, length=0)
    axis.grid(axis="y", visible=False)
    axis.set(xlim=(0, 1), ylim=(-0.5, 2.5), xlabel="PR-AUC (mean and SD of 25 folds)")
    axis.set_title("Removing the hobby costs far more than removing eight other features")
    axis.legend(loc="lower left")
    return figure


def plot_cost(oof: pd.DataFrame) -> plt.Figure:
    """Cost per claim at each threshold, and the selected thresholds."""
    figure, axis = plt.subplots(figsize=(7, 4))
    for model in ("logreg", "network"):
        part = oof[oof["model"] == model]
        cost = cost_curve(part["y"], part["score"], COST_RATIO)
        threshold = pick_threshold(part["y"], part["score"], COST_RATIO)
        axis.plot(THRESHOLDS, cost, color=COLORS[model], label=NAMES[model])
        axis.plot(
            threshold,
            cost[np.isclose(THRESHOLDS, threshold)][0],
            "o",
            color=COLORS[model],
            markersize=10,
            label=f"Selected threshold: {threshold:.2f}",
            **RING,
        )
    axis.set(xlim=(0, 1), ylim=(0, None), xlabel="Threshold", ylabel="Cost per claim")
    axis.set_title(f"Cost, assuming one missed fraud equals {COST_RATIO} false alarms")
    axis.legend(loc="lower right")
    return figure


def save_figures(oof: pd.DataFrame) -> list[str]:
    """Draw and save every figure as PNG, and return the file names."""
    folds = score_folds(oof)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(STYLE):
        figures = {
            "pr_auc_by_model": plot_pr_auc(folds),
            "precision_recall": plot_pr_curves(oof),
            "calibration": plot_calibration(oof),
            "ablation": plot_ablation(folds),
            "cost_by_threshold": plot_cost(oof),
        }
        for name, figure in figures.items():
            figure.savefig(FIGURES_DIR / f"{name}.png", bbox_inches="tight")
            plt.close(figure)
    return [f"{name}.png" for name in figures]
