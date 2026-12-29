"""The four models compared in this project, all with a scikit-learn style interface."""

import contextlib
import os

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.class_weight import compute_class_weight

from fraud_triage.config import BATCH_SIZE, CATEGORICAL_FEATURES, EPOCHS, RULE_FEATURES, SEED

# Read by TensorFlow when it is first imported, which happens lazily in import_keras.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")


def import_keras():
    """Import Keras only when needed, with deterministic single-threaded operations.

    The network is tiny: extra threads only slow down the parallel cross-validation.
    """
    import keras
    import tensorflow as tf

    tf.get_logger().setLevel("ERROR")
    tf.config.experimental.enable_op_determinism()
    # Threads can only be configured before TensorFlow runs its first operation.
    with contextlib.suppress(RuntimeError):
        tf.config.threading.set_intra_op_parallelism_threads(1)
        tf.config.threading.set_inter_op_parallelism_threads(1)
    return keras


def build_preprocessor(features: list[str]) -> ColumnTransformer:
    """One-hot encode the categorical features and standardize the numeric ones."""
    categorical = [name for name in features if name in CATEGORICAL_FEATURES]
    numeric = [name for name in features if name not in CATEGORICAL_FEATURES]
    return ColumnTransformer(
        [
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
            ("num", StandardScaler(), numeric),
        ]
    )


def build_logreg(features: list[str], class_weight: str | None = None) -> Pipeline:
    """Logistic regression with default regularization."""
    return Pipeline(
        [
            ("preprocess", build_preprocessor(features)),
            ("model", LogisticRegression(class_weight=class_weight, max_iter=2000)),
        ]
    )


class TwoFeatureRule(ClassifierMixin, BaseEstimator):
    """Flag a claim if its incident severity or its hobby is a high-fraud category.

    High-fraud categories are learned from the training data only: at least `min_rate` of
    their claims are fraudulent and they have at least `min_count` claims. The score is the
    training fraud rate of the claim's group (flagged or not flagged).
    """

    def __init__(self, min_rate: float = 0.5, min_count: int = 10):
        self.min_rate = min_rate
        self.min_count = min_count

    def fit(self, X: pd.DataFrame, y) -> "TwoFeatureRule":
        y = pd.Series(np.asarray(y), index=X.index)
        self.classes_ = np.array([0, 1])
        self.high_risk_ = {}
        for feature in RULE_FEATURES:
            stats = y.groupby(X[feature]).agg(["mean", "size"])
            risky = (stats["mean"] >= self.min_rate) & (stats["size"] >= self.min_count)
            self.high_risk_[feature] = sorted(stats.index[risky])
        flagged = self.flag(X)
        base_rate = y.mean()
        self.rates_ = [
            float(y[group].mean()) if group.any() else float(base_rate)
            for group in (~flagged, flagged)
        ]
        return self

    def flag(self, X: pd.DataFrame) -> np.ndarray:
        """Return True for the claims that meet the rule."""
        hits = [X[feature].isin(values) for feature, values in self.high_risk_.items()]
        return np.logical_or.reduce(hits)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        score = np.where(self.flag(X), self.rates_[1], self.rates_[0])
        return np.column_stack([1 - score, score])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


class NeuralNetwork(ClassifierMixin, BaseEstimator):
    """Dense network with 16 and 8 ReLU units and a sigmoid output, trained with Adam."""

    def __init__(
        self,
        features: list[str],
        class_weight: str | None = None,
        epochs: int = EPOCHS,
        seed: int = SEED,
    ):
        self.features = features
        self.class_weight = class_weight
        self.epochs = epochs
        self.seed = seed

    def fit(self, X: pd.DataFrame, y, snapshot_data=None, snapshot_epochs=()) -> "NeuralNetwork":
        """Train the network.

        If `snapshot_data` is given, `snapshots_` stores its scores after each epoch in
        `snapshot_epochs`, so one run is enough to compare several training lengths.
        """
        keras = import_keras()
        y = np.asarray(y, dtype="float32")
        self.classes_ = np.array([0, 1])
        self.preprocessor_ = build_preprocessor(self.features)
        inputs = self.preprocessor_.fit_transform(X).astype("float32")
        weights = None
        if self.class_weight:
            values = compute_class_weight(self.class_weight, classes=self.classes_, y=y)
            weights = dict(enumerate(values.tolist()))

        keras.backend.clear_session()
        keras.utils.set_random_seed(self.seed)
        self.network_ = keras.Sequential(
            [
                keras.layers.Input((inputs.shape[1],)),
                keras.layers.Dense(16, activation="relu"),
                keras.layers.Dense(8, activation="relu"),
                keras.layers.Dense(1, activation="sigmoid"),
            ]
        )
        self.network_.compile(optimizer="adam", loss="binary_crossentropy")

        self.snapshots_ = {}

        def take_snapshot(epoch, logs=None):
            if epoch + 1 in snapshot_epochs:
                self.snapshots_[epoch + 1] = self.predict_proba(snapshot_data)[:, 1]

        self.network_.fit(
            inputs,
            y,
            epochs=self.epochs,
            batch_size=BATCH_SIZE,
            class_weight=weights,
            callbacks=[keras.callbacks.LambdaCallback(on_epoch_end=take_snapshot)],
            verbose=0,
        )
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        inputs = self.preprocessor_.transform(X).astype("float32")
        score = np.asarray(self.network_(inputs, training=False))[:, 0].astype("float64")
        return np.column_stack([1 - score, score])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)
