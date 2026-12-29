"""Metrics, cost-based thresholds and confidence intervals."""

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from fraud_triage.config import BOOTSTRAP_SAMPLES, SEED

THRESHOLDS = np.round(np.arange(0.01, 1.0, 0.01), 2)


def ranking_metrics(y, score) -> dict[str, float]:
    """Threshold-free metrics. PR-AUC is computed as average precision."""
    return {
        "pr_auc": float(average_precision_score(y, score)),
        "roc_auc": float(roc_auc_score(y, score)),
        "brier": float(brier_score_loss(y, score)),
    }


def threshold_metrics(y, score, threshold: float, cost_ratio: float) -> dict[str, float]:
    """Metrics of the decisions `score >= threshold`. Cost is in false alarms per claim."""
    y = np.asarray(y).astype(bool)
    flagged = np.asarray(score) >= threshold
    tp, fp = int((flagged & y).sum()), int((flagged & ~y).sum())
    fn = int((~flagged & y).sum())
    return {
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0,
        "flagged_share": float(flagged.mean()),
        "cost_per_claim": (cost_ratio * fn + fp) / len(y),
    }


def cost_curve(y, score, cost_ratio: float) -> np.ndarray:
    """Cost per claim at each value of THRESHOLDS."""
    y = np.asarray(y).astype(bool)
    flagged = np.asarray(score)[:, None] >= THRESHOLDS
    missed = (~flagged & y[:, None]).sum(axis=0)
    false_alarms = (flagged & ~y[:, None]).sum(axis=0)
    return (cost_ratio * missed + false_alarms) / len(y)


def pick_threshold(y, score, cost_ratio: float) -> float:
    """Threshold with the lowest cost; the middle one if several are tied."""
    cost = cost_curve(y, score, cost_ratio)
    tied = np.flatnonzero(np.isclose(cost, cost.min()))
    return float(THRESHOLDS[tied[len(tied) // 2]])


def reliability_table(y, score, bins: int = 10) -> pd.DataFrame:
    """Mean predicted probability and observed fraud rate in equal-width bins."""
    frame = pd.DataFrame({"y": np.asarray(y), "score": np.asarray(score)})
    frame["bin"] = np.minimum((frame["score"] * bins).astype(int), bins - 1)
    return frame.groupby("bin").agg(
        predicted=("score", "mean"), observed=("y", "mean"), count=("y", "size")
    )


def wilson_interval(successes: int, total: int) -> list[float] | None:
    """95% Wilson interval for a proportion, or None without data."""
    if total == 0:
        return None
    interval = binomtest(successes, total).proportion_ci(method="wilson")
    return [float(interval.low), float(interval.high)]


def bootstrap_metrics(
    y, scores: dict[str, np.ndarray], thresholds: dict[str, float], cost_ratio: float
) -> dict[str, pd.DataFrame]:
    """Metrics of each model on the same stratified bootstrap samples (one row per sample)."""
    y = np.asarray(y)
    rng = np.random.default_rng(SEED)
    groups = [np.flatnonzero(y == label) for label in (0, 1)]
    rows = {name: [] for name in scores}
    for _ in range(BOOTSTRAP_SAMPLES):
        sample = np.concatenate([rng.choice(group, len(group)) for group in groups])
        for name, score in scores.items():
            rows[name].append(
                {
                    **ranking_metrics(y[sample], score[sample]),
                    **threshold_metrics(y[sample], score[sample], thresholds[name], cost_ratio),
                }
            )
    return {name: pd.DataFrame(values) for name, values in rows.items()}


def percentile_interval(values) -> list[float]:
    """95% percentile interval."""
    return [float(limit) for limit in np.percentile(values, [2.5, 97.5])]
