"""Cross-validate the candidates, choose thresholds and fit the final models."""

import json
from pathlib import Path

import joblib
import pandas as pd

from fraud_triage.config import (
    COST_RATIO,
    CV_RESULTS_PATH,
    EPOCHS,
    FEATURES,
    MODELS_DIR,
    OOF_PATH,
    TARGET,
)
from fraud_triage.models import NeuralNetwork, TwoFeatureRule, build_logreg
from fraud_triage.validation import cross_validate, final_threshold, summarize


def write_json(content: dict, path: Path) -> None:
    """Write JSON with floats rounded to 4 decimals, to keep version diffs readable."""

    def rounded(value):
        if isinstance(value, dict):
            return {key: rounded(item) for key, item in value.items()}
        if isinstance(value, list):
            return [rounded(item) for item in value]
        return round(float(value), 4) if isinstance(value, float) else value

    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(rounded(content), indent=2) + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")


def fit_final_models(train: pd.DataFrame) -> dict:
    """Fit the three selected models, without class weights, on the whole training set."""
    X, y = train[FEATURES], train[TARGET]
    return {
        "rule": TwoFeatureRule().fit(X, y),
        "logreg": build_logreg(FEATURES).fit(X, y),
        "network": NeuralNetwork(FEATURES).fit(X, y),
    }


def save_models(models: dict, thresholds: dict[str, float], folder: Path = MODELS_DIR) -> None:
    """Save everything the app needs for inference."""
    folder.mkdir(parents=True, exist_ok=True)
    joblib.dump(models["logreg"], folder / "logreg.joblib")
    joblib.dump(models["network"].preprocessor_, folder / "network_preprocessor.joblib")
    models["network"].network_.save(folder / "network.keras")
    rule = models["rule"]
    metadata = {
        "features": FEATURES,
        "epochs": EPOCHS,
        "cost_ratio": COST_RATIO,
        "thresholds": thresholds,
        "rule": {"high_risk": rule.high_risk_, "fraud_rates": rule.rates_},
    }
    write_json(metadata, folder / "metadata.json")


def run_training(train: pd.DataFrame) -> dict:
    """Run the whole training stage and return the cross-validation summary."""
    oof = cross_validate(train)
    OOF_PATH.parent.mkdir(parents=True, exist_ok=True)
    oof.to_parquet(OOF_PATH)
    results = summarize(oof, train)
    write_json(results, CV_RESULTS_PATH)
    models = fit_final_models(train)
    save_models(models, {name: final_threshold(oof, name) for name in models})
    return results
