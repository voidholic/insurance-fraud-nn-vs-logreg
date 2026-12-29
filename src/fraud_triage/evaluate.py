"""Evaluate the saved models on the held-out test set. Nothing is chosen here."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

from fraud_triage.config import (
    BOOTSTRAP_SAMPLES,
    COST_RATIO,
    FEATURES,
    MODELS_DIR,
    RANDOM_SPLITS,
    SEED,
    TARGET,
    TEST_RESULTS_PATH,
)
from fraud_triage.metrics import (
    bootstrap_metrics,
    percentile_interval,
    ranking_metrics,
    threshold_metrics,
)
from fraud_triage.models import NeuralNetwork, TwoFeatureRule, build_logreg, import_keras
from fraud_triage.train import write_json


def load_models(folder: Path = MODELS_DIR) -> tuple[dict, dict]:
    """Load the saved models and their metadata."""
    metadata = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
    rule = TwoFeatureRule()
    rule.high_risk_, rule.rates_ = metadata["rule"]["high_risk"], metadata["rule"]["fraud_rates"]
    network = NeuralNetwork(metadata["features"], epochs=metadata["epochs"])
    network.preprocessor_ = joblib.load(folder / "network_preprocessor.joblib")
    network.network_ = import_keras().models.load_model(folder / "network.keras")
    models = {"rule": rule, "logreg": joblib.load(folder / "logreg.joblib"), "network": network}
    return models, metadata


def course_reference(train: pd.DataFrame, test: pd.DataFrame) -> dict:
    """Course setup (class weights and a fixed 0.5 threshold) on the same split."""
    models = {
        "logreg": build_logreg(FEATURES, "balanced"),
        "network": NeuralNetwork(FEATURES, "balanced"),
    }
    results = {}
    for name, model in models.items():
        score = model.fit(train[FEATURES], train[TARGET]).predict_proba(test[FEATURES])[:, 1]
        results[name] = {
            **ranking_metrics(test[TARGET], score),
            **threshold_metrics(test[TARGET], score, 0.5, COST_RATIO),
        }
    return results


def split_sensitivity(train: pd.DataFrame, test: pd.DataFrame, fixed: dict[str, float]) -> dict:
    """Compare the PR-AUC on the fixed test set with the PR-AUC on many random splits.

    A diagnostic of how lucky or unlucky the fixed split is. No model is chosen with it, and
    the network is left out because it would need hundreds of extra training runs.
    """
    claims = pd.concat([train, test]).sort_index()
    splitter = StratifiedShuffleSplit(RANDOM_SPLITS, test_size=len(test), random_state=SEED)
    values = {"rule": [], "logreg": []}
    for train_rows, test_rows in splitter.split(claims, claims[TARGET]):
        fit_part, test_part = claims.iloc[train_rows], claims.iloc[test_rows]
        for name, model in (("rule", TwoFeatureRule()), ("logreg", build_logreg(FEATURES))):
            model.fit(fit_part[FEATURES], fit_part[TARGET])
            score = model.predict_proba(test_part[FEATURES])[:, 1]
            values[name].append(ranking_metrics(test_part[TARGET], score)["pr_auc"])
    return {
        name: {
            "random_splits": RANDOM_SPLITS,
            "pr_auc_mean": float(np.mean(scores)),
            "pr_auc_sd": float(np.std(scores, ddof=1)),
            "fixed_split_pr_auc": fixed[name],
            "share_of_splits_at_or_below_fixed": float(np.mean(np.array(scores) <= fixed[name])),
        }
        for name, scores in values.items()
    }


def run_evaluation(train: pd.DataFrame, test: pd.DataFrame) -> dict:
    """Evaluate the saved models with bootstrap intervals and write the results."""
    models, metadata = load_models()
    y = test[TARGET].to_numpy()
    thresholds = metadata["thresholds"]
    scores = {name: model.predict_proba(test[FEATURES])[:, 1] for name, model in models.items()}
    samples = bootstrap_metrics(y, scores, thresholds, COST_RATIO)

    results = {}
    for name, score in scores.items():
        values = {
            **ranking_metrics(y, score),
            **threshold_metrics(y, score, thresholds[name], COST_RATIO),
        }
        results[name] = {
            "threshold": thresholds[name],
            **{
                metric: {"value": value, "ci": percentile_interval(samples[name][metric])}
                for metric, value in values.items()
            },
        }
    differences = {
        f"{model} - {reference}": {
            metric: {
                "value": results[model][metric]["value"] - results[reference][metric]["value"],
                "ci": percentile_interval(samples[model][metric] - samples[reference][metric]),
            }
            for metric in ("pr_auc", "brier", "f1", "cost_per_claim")
        }
        for model, reference in (("network", "logreg"), ("logreg", "rule"))
    }
    summary = {
        "settings": {
            "claims": len(test),
            "frauds": int(np.sum(y)),
            "bootstrap_samples": BOOTSTRAP_SAMPLES,
            "cost_ratio": COST_RATIO,
        },
        "models": results,
        "differences": differences,
        "course_reference": course_reference(train, test),
        "split_sensitivity": split_sensitivity(
            train, test, {name: results[name]["pr_auc"]["value"] for name in ("rule", "logreg")}
        ),
    }
    write_json(summary, TEST_RESULTS_PATH)
    return summary
