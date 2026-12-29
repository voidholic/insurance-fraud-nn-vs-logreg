import numpy as np
import pytest

from fraud_triage.config import FEATURES, TARGET
from fraud_triage.data import load_claims, split_claims
from fraud_triage.metrics import pick_threshold, threshold_metrics
from fraud_triage.models import TwoFeatureRule, build_logreg
from fraud_triage.predict import load_models
from fraud_triage.train import fit_final_models, save_models
from fraud_triage.validation import cross_validate, score_folds


@pytest.fixture
def split(claims_csv):
    return split_claims(load_claims(claims_csv))


def test_logreg_beats_the_dummy_in_cross_validation(split):
    train, _ = split
    oof = cross_validate(train, ["dummy", "logreg"], workers=1)
    pr_auc = score_folds(oof).groupby("model")["pr_auc"].mean()

    assert oof.groupby(["model", "repeat"])["row"].nunique().eq(len(train)).all()
    assert pr_auc["logreg"] > pr_auc["dummy"] + 0.2


def test_rule_learns_high_risk_categories_from_training_data(split):
    train, test = split
    rule = TwoFeatureRule().fit(train[FEATURES], train[TARGET])

    assert "Major Damage" in rule.high_risk_["incident_severity"]
    assert rule.high_risk_["insured_hobbies"] == ["chess"]
    expected = (test["incident_severity"] == "Major Damage") | (test["insured_hobbies"] == "chess")
    assert np.array_equal(rule.predict(test[FEATURES]), expected.astype(int))


def test_preprocessing_ignores_categories_unseen_in_training(split):
    train, test = split
    model = build_logreg(FEATURES).fit(train[FEATURES], train[TARGET])
    unseen = test[FEATURES].assign(insured_hobbies="surfing")

    assert np.isfinite(model.predict_proba(unseen)).all()


def test_threshold_moves_with_the_cost_of_missing_fraud():
    y = np.array([0, 0, 0, 1, 0, 1])
    score = np.array([0.1, 0.2, 0.4, 0.3, 0.6, 0.8])

    cheap = pick_threshold(y, score, cost_ratio=0.5)
    expensive = pick_threshold(y, score, cost_ratio=10)
    assert expensive <= 0.3 < cheap
    metrics = threshold_metrics(y, score, expensive, cost_ratio=10)
    assert metrics["recall"] == 1
    assert metrics["precision"] == 0.5
    assert metrics["cost_per_claim"] == pytest.approx(2 / 6)


def test_saved_models_give_the_same_predictions(split, tmp_path):
    train, test = split
    models = fit_final_models(train)
    save_models(models, {"thresholds": dict.fromkeys(models, 0.2)}, tmp_path)
    loaded, metadata = load_models(tmp_path)

    assert metadata["thresholds"]["network"] == 0.2
    for name, model in models.items():
        before, after = (m.predict_proba(test[FEATURES]) for m in (model, loaded[name]))
        np.testing.assert_allclose(before, after, atol=1e-4)
