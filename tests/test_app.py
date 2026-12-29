"""Smoke tests of the app with the versioned models and metrics (no dataset needed)."""

import json

import pytest
from streamlit.testing.v1 import AppTest

from fraud_triage.config import CV_RESULTS_PATH, PROJECT_ROOT


@pytest.fixture
def app() -> AppTest:
    path = PROJECT_ROOT / "app" / "streamlit_app.py"
    return AppTest.from_file(str(path), default_timeout=60).run()


def page_text(app: AppTest) -> str:
    elements = [*app.markdown, *app.caption, *app.info, *app.warning]
    return "\n".join(element.value for element in elements)


def test_app_loads_and_reads_metrics_from_reports(app):
    results = json.loads(CV_RESULTS_PATH.read_text(encoding="utf-8"))
    expected = f"{results['models']['logreg']['pr_auc']['mean']:.3f}"

    assert not app.exception
    assert [metric.label for metric in app.metric] == ["Logistic regression", "Neural network"]
    assert expected in app.table[1].value.loc["Logistic regression", "PR-AUC"]


@pytest.mark.parametrize(
    ("example", "message", "flags"),
    [
        ("Low estimated risk", "Both models agree:** no flag", 0),
        ("Both models flag it", "Both models agree:** flag", 2),
        ("The models disagree", "only the neural network flags", 1),
    ],
)
def test_examples_give_the_verdict_they_announce(app, example, message, flags):
    app.selectbox(key="example").select(example).run()

    assert not app.exception
    assert message in page_text(app)
    assert page_text(app).count("Flag for review") == flags


def test_editing_an_example_updates_the_warning_and_keeps_the_claim_valid(app):
    app.selectbox(key="example").select("The models disagree").run()
    assert "Near the threshold" not in page_text(app)

    app.selectbox(key="insured_hobbies").select("polo").run()
    assert app.selectbox(key="example").value is None
    assert page_text(app).count("Near the threshold") == 1

    app.selectbox(key="incident_type").select("Parked Car").run()
    assert not app.exception
    assert app.selectbox(key="collision_type").value == "Unknown"
