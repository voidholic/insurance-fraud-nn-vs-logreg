"""Load the saved models and score single claims. Used by the app."""

import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import pandas as pd

from fraud_triage.config import MODELS_DIR
from fraud_triage.models import NeuralNetwork, TwoFeatureRule, import_keras


@dataclass(frozen=True)
class Prediction:
    """Estimated fraud probability of one claim and the decision that follows from it."""

    probability: float
    threshold: float
    margin: float

    @property
    def flagged(self) -> bool:
        return self.probability >= self.threshold

    @property
    def near_threshold(self) -> bool:
        return abs(self.probability - self.threshold) <= self.margin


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


def predict_claim(models: dict, metadata: dict, claim: dict) -> dict[str, Prediction]:
    """Score one claim with logistic regression and the neural network."""
    row = pd.DataFrame([claim])[metadata["features"]]
    return {
        name: Prediction(
            probability=float(models[name].predict_proba(row)[0, 1]),
            threshold=metadata["thresholds"][name],
            margin=metadata["near_margins"][name],
        )
        for name in ("logreg", "network")
    }
