"""Repeated cross-validation on the training set: every modeling decision is made here."""

import os

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import RepeatedStratifiedKFold

from fraud_triage.config import (
    COST_RATIO,
    COST_RATIOS,
    CV_FOLDS,
    CV_REPEATS,
    EPOCH_CHECK,
    EPOCHS,
    FEATURES,
    RULE_FEATURES,
    SEED,
    TARGET,
)
from fraud_triage.metrics import (
    pick_threshold,
    ranking_metrics,
    threshold_metrics,
    wilson_interval,
)
from fraud_triage.models import NeuralNetwork, TwoFeatureRule, build_logreg

NO_HOBBIES = [name for name in FEATURES if name != "insured_hobbies"]

SKLEARN_CANDIDATES = {
    "dummy": lambda: DummyClassifier(strategy="prior"),
    "rule": TwoFeatureRule,
    "logreg": lambda: build_logreg(FEATURES),
    "logreg_weighted": lambda: build_logreg(FEATURES, "balanced"),
    "logreg_no_hobbies": lambda: build_logreg(NO_HOBBIES),
    "logreg_two_features": lambda: build_logreg(RULE_FEATURES),
}
# name: (features, class_weight, epochs whose predictions are kept)
NETWORK_CANDIDATES = {
    "network": (FEATURES, None, EPOCH_CHECK),
    "network_weighted": (FEATURES, "balanced", EPOCH_CHECK),
    "network_no_hobbies": (NO_HOBBIES, None, [EPOCHS]),
    "network_two_features": (RULE_FEATURES, None, [EPOCHS]),
}

MAIN_MODELS = ["dummy", "rule", "logreg", "network"]
AGE_BINS = [0, 30, 40, 50, 200]
AGE_LABELS = ["under 30", "30-39", "40-49", "50 and over"]
LOWER_IS_BETTER = {"brier", "cost_per_claim"}

# (model, reference): differences are model minus reference on the same folds.
COMPARISONS = [
    ("network", "logreg"),
    ("logreg", "rule"),
    ("network", "rule"),
    ("logreg_weighted", "logreg"),
    ("network_weighted", "network"),
    ("logreg_no_hobbies", "logreg"),
    ("network_no_hobbies", "network"),
    ("logreg_two_features", "logreg"),
    ("network_two_features", "network"),
    ("network_20_epochs", "network"),
    ("network_50_epochs", "network"),
]


def candidate_name(name: str, epochs: int) -> str:
    """Name of a network variant; the default number of epochs has no suffix."""
    return name if epochs == EPOCHS else f"{name}_{epochs}_epochs"


def _fit_and_score(name: str, claims: pd.DataFrame, split: int, train_rows, valid_rows) -> list:
    """Fit one candidate on one fold and return its validation predictions."""
    train, valid = claims.iloc[train_rows], claims.iloc[valid_rows]
    if name in SKLEARN_CANDIDATES:
        model = SKLEARN_CANDIDATES[name]().fit(train[FEATURES], train[TARGET])
        scores = {name: model.predict_proba(valid[FEATURES])[:, 1]}
    else:
        features, class_weight, epochs = NETWORK_CANDIDATES[name]
        # A different seed per split, so the CV spread includes the network's own randomness.
        model = NeuralNetwork(features, class_weight, epochs=max(epochs), seed=SEED + split)
        model.fit(train[FEATURES], train[TARGET], valid[FEATURES], epochs)
        scores = {candidate_name(name, n): model.snapshots_[n] for n in epochs}
    return [
        pd.DataFrame(
            {
                "model": label,
                "repeat": split // CV_FOLDS,
                "fold": split % CV_FOLDS,
                "row": valid.index,
                "y": valid[TARGET].to_numpy(),
                "score": score,
            }
        )
        for label, score in scores.items()
    ]


def cross_validate(
    claims: pd.DataFrame, names: list[str] | None = None, workers: int | None = None
) -> pd.DataFrame:
    """Return the out-of-fold predictions of every candidate, in long format."""
    names = names or [*SKLEARN_CANDIDATES, *NETWORK_CANDIDATES]
    splitter = RepeatedStratifiedKFold(n_splits=CV_FOLDS, n_repeats=CV_REPEATS, random_state=SEED)
    splits = list(splitter.split(claims, claims[TARGET]))
    # Half the logical cores, at most 8: each worker loads its own copy of TensorFlow.
    workers = workers or max(1, min(8, (os.cpu_count() or 2) // 2))
    jobs = Parallel(n_jobs=workers)(
        delayed(_fit_and_score)(name, claims, split, train_rows, valid_rows)
        for name in names
        for split, (train_rows, valid_rows) in enumerate(splits)
    )
    return pd.concat([frame for job in jobs for frame in job], ignore_index=True)


def score_folds(oof: pd.DataFrame, cost_ratio: float = COST_RATIO) -> pd.DataFrame:
    """Compute metrics per model, repeat and fold.

    Each fold uses the threshold that minimizes the cost on the other folds of its repeat,
    so a fold never takes part in choosing its own threshold.
    """
    rows = []
    for (model, repeat, fold), valid in oof.groupby(["model", "repeat", "fold"]):
        others = oof[(oof["model"] == model) & (oof["repeat"] == repeat) & (oof["fold"] != fold)]
        threshold = pick_threshold(others["y"], others["score"], cost_ratio)
        rows.append(
            {
                "model": model,
                "repeat": repeat,
                "fold": fold,
                "threshold": threshold,
                **ranking_metrics(valid["y"], valid["score"]),
                **threshold_metrics(valid["y"], valid["score"], threshold, cost_ratio),
            }
        )
    return pd.DataFrame(rows)


def final_threshold(oof: pd.DataFrame, model: str, cost_ratio: float = COST_RATIO) -> float:
    """Threshold for the final model, chosen with all its out-of-fold predictions."""
    predictions = oof[oof["model"] == model]
    return pick_threshold(predictions["y"], predictions["score"], cost_ratio)


def near_threshold_margin(oof: pd.DataFrame, model: str, threshold: float) -> dict:
    """Distance from the threshold within which retraining tends to change the decision.

    Each claim has one out-of-fold score per CV repeat, from models trained on different
    subsets. Among the claims whose decision is not the same in every repeat, this is the
    90th percentile of the distance between their mean score and the threshold. The number
    of unstable claims shows how much evidence supports the margin.
    """
    predictions = oof[oof["model"] == model]
    scores = predictions.pivot(index="row", columns="repeat", values="score")
    votes = (scores >= threshold).mean(axis=1)
    unstable = votes.between(0, 1, inclusive="neither")
    distance = (scores.mean(axis=1) - threshold).abs()
    margin = round(float(distance[unstable].quantile(0.9)), 2) if unstable.any() else 0.0
    return {"margin": margin, "unstable_claims": int(unstable.sum())}


def paired_difference(folds: pd.DataFrame, model: str, reference: str, metric: str) -> dict:
    """Mean paired difference with a 95% CI (Nadeau-Bengio corrected resampled t interval).

    Folds of repeated CV share training data, so the naive interval would be too narrow.
    """
    table = folds.pivot(index=["repeat", "fold"], columns="model", values=metric)
    difference = (table[model] - table[reference]).to_numpy()
    n = len(difference)
    variance = difference.var(ddof=1) * (1 / n + 1 / (CV_FOLDS - 1))
    margin = stats.t.ppf(0.975, n - 1) * np.sqrt(variance)
    mean = difference.mean()
    better = difference < 0 if metric in LOWER_IS_BETTER else difference > 0
    return {
        "mean": mean,
        "ci_low": mean - margin,
        "ci_high": mean + margin,
        "folds_better": int(better.sum()),
        "folds": n,
    }


def subgroup_metrics(oof: pd.DataFrame, folds: pd.DataFrame, claims: pd.DataFrame) -> list[dict]:
    """Recall and false positive rate by sex and age band, with 95% Wilson intervals.

    Uses the first CV repeat, where every training claim is predicted exactly once.
    """
    groups = pd.DataFrame(
        {
            "sex": claims["insured_sex"],
            "age": pd.cut(claims["age"], AGE_BINS, labels=AGE_LABELS, right=False).astype(str),
        }
    )
    first = oof[(oof["repeat"] == 0) & oof["model"].isin(MAIN_MODELS[1:])]
    first = first.merge(folds[["model", "repeat", "fold", "threshold"]]).join(groups, on="row")
    first["flagged"] = first["score"] >= first["threshold"]
    rows = []
    for attribute in groups:
        for (model, group), part in first.groupby(["model", attribute]):
            fraud, legitimate = part[part["y"] == 1], part[part["y"] == 0]
            caught, false_alarms = int(fraud["flagged"].sum()), int(legitimate["flagged"].sum())
            rows.append(
                {
                    "model": model,
                    "attribute": attribute,
                    "group": group,
                    "claims": len(part),
                    "frauds": len(fraud),
                    "recall": caught / len(fraud) if len(fraud) else None,
                    "recall_ci": wilson_interval(caught, len(fraud)),
                    "false_positive_rate": false_alarms / len(legitimate)
                    if len(legitimate)
                    else None,
                    "false_positive_rate_ci": wilson_interval(false_alarms, len(legitimate)),
                }
            )
    return rows


def summarize(oof: pd.DataFrame, claims: pd.DataFrame) -> dict:
    """Collect every cross-validation result reported by the project."""
    by_cost = {ratio: score_folds(oof, ratio) for ratio in COST_RATIOS}
    folds = by_cost[COST_RATIO]
    metrics = [name for name in folds if name not in ("model", "repeat", "fold")]
    models = {}
    for model, part in folds.groupby("model"):
        predictions = oof[oof["model"] == model]
        models[model] = {
            **{name: {"mean": part[name].mean(), "sd": part[name].std()} for name in metrics},
            "mean_predicted": predictions["score"].mean(),
            "fraud_rate": predictions["y"].mean(),
        }
    sensitivity = {
        str(ratio): {
            model: {
                "threshold": final_threshold(oof, model, ratio),
                **table[table["model"] == model][
                    ["recall", "precision", "flagged_share", "cost_per_claim"]
                ]
                .mean()
                .to_dict(),
            }
            for model in MAIN_MODELS
        }
        for ratio, table in by_cost.items()
    }
    return {
        "settings": {
            "claims": len(claims),
            "folds": CV_FOLDS,
            "repeats": CV_REPEATS,
            "seed": SEED,
            "cost_ratio": COST_RATIO,
        },
        "models": models,
        "comparisons": [
            {
                "model": model,
                "reference": reference,
                **{
                    metric: paired_difference(folds, model, reference, metric)
                    for metric in ("pr_auc", "brier", "f1", "cost_per_claim")
                },
            }
            for model, reference in COMPARISONS
        ],
        "cost_sensitivity": sensitivity,
        "near_threshold": {
            name: near_threshold_margin(oof, name, final_threshold(oof, name))
            for name in ("logreg", "network")
        },
        "subgroups": subgroup_metrics(oof, folds, claims),
    }
