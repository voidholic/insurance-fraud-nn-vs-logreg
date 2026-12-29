"""Streamlit app: compare both models on one claim. Inference only, nothing is trained here."""

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

# Streamlit Community Cloud installs requirements.txt but not this package.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fraud_triage.config import CV_RESULTS_PATH, FIGURES_DIR, TEST_RESULTS_PATH
from fraud_triage.predict import Prediction, load_models, predict_claim

MODEL_NAMES = {
    "logreg": "Logistic regression",
    "network": "Neural network",
    "rule": "Two-feature rule (reference)",
}
LABELS = {
    "incident_type": "Incident type",
    "incident_severity": "Incident severity",
    "collision_type": "Collision type",
    "number_of_vehicles_involved": "Vehicles involved",
    "total_claim_amount": "Total claim amount (USD)",
    "property_damage": "Property damage",
    "police_report_available": "Police report available",
    "bodily_injuries": "Bodily injuries",
    "witnesses": "Witnesses",
    "insured_hobbies": "Insured person's hobby",
}
COLUMN_ORDER = [
    "incident_type",
    "incident_severity",
    "collision_type",
    "number_of_vehicles_involved",
    "property_damage",
    "bodily_injuries",
    "witnesses",
    "police_report_available",
    "insured_hobbies",
    "total_claim_amount",
]


def example(*values) -> dict:
    return dict(zip(COLUMN_ORDER, values, strict=True))


EXAMPLES = {
    "Low estimated risk": example(
        "Parked Car", "Minor Damage", "Unknown", 1, "NO", 0, 1, "YES", "golf", 5000
    ),
    "Both models flag it": example(
        "Single Vehicle Collision", "Major Damage", "Rear Collision", 1, "YES", 1, 2, "YES",
        "chess", 60600,
    ),
    "The models disagree": example(
        "Single Vehicle Collision", "Minor Damage", "Side Collision", 1, "Unknown", 0, 2,
        "Unknown", "yachting", 48950,
    ),
}  # fmt: skip


@st.cache_resource(show_spinner="Loading models...")
def get_models() -> tuple[dict, dict]:
    return load_models()


@st.cache_data
def get_results() -> tuple[dict, dict]:
    paths = (CV_RESULTS_PATH, TEST_RESULTS_PATH)
    cv, test = (json.loads(path.read_text(encoding="utf-8")) for path in paths)
    return cv, test


def display(value) -> str:
    """Readable version of a dataset value."""
    if isinstance(value, str):
        return value.capitalize() if value.isupper() else value
    return f"{value:.0f}"


def apply_example() -> None:
    st.session_state.update(EXAMPLES.get(st.session_state["example"], {}))


def mark_as_custom() -> None:
    """Clear the example once the claim is edited, so its name never describes other values."""
    st.session_state["example"] = None


def claim_form(options_by_incident: dict) -> dict:
    """Draw the inputs. The options depend on the incident type, as in the training data."""
    st.selectbox(
        "Start from an example",
        list(EXAMPLES),
        key="example",
        placeholder="Custom claim",
        on_change=apply_example,
    )
    incident = st.selectbox(
        LABELS["incident_type"],
        list(options_by_incident),
        key="incident_type",
        on_change=mark_as_custom,
    )
    options = options_by_incident[incident]
    claim = {"incident_type": incident}
    for position, name in enumerate(COLUMN_ORDER[1:-1]):
        # A value kept from another incident type may not exist for this one.
        if st.session_state.get(name) not in options[name]:
            st.session_state[name] = options[name][0]
        if position % 2 == 0:  # One row per pair keeps the reading order on phones.
            columns = st.columns(2)
        with columns[position % 2]:
            claim[name] = st.selectbox(
                LABELS[name],
                options[name],
                key=name,
                format_func=display,
                on_change=mark_as_custom,
            )
    low, high = (int(limit) for limit in options["total_claim_amount"])
    amount = st.session_state["total_claim_amount"]
    st.session_state["total_claim_amount"] = min(max(amount, low), high)
    claim["total_claim_amount"] = st.number_input(
        LABELS["total_claim_amount"],
        low,
        high,
        step=500,
        key="total_claim_amount",
        on_change=mark_as_custom,
    )
    st.caption(
        f"Training range for this incident type: {low:,} to {high:,} USD. "
        "Only values seen in training can be selected."
    )
    return claim


def show_prediction(name: str, prediction: Prediction) -> None:
    """Card with the probability, threshold and decision of one model."""
    with st.container(border=True):
        st.metric(MODEL_NAMES[name], f"{prediction.probability:.1%}")
        st.caption(f"Estimated fraud probability · Threshold: {prediction.threshold:.0%}")
        if prediction.flagged:
            st.badge("Flag for review", icon=":material/flag:", color="orange")
        else:
            st.badge("No flag", icon=":material/remove:", color="gray")
        if prediction.near_threshold:
            st.badge("Near the threshold", icon=":material/warning:", color="blue")


def show_results(predictions: dict[str, Prediction], metadata: dict, cv: dict) -> None:
    for column, (name, prediction) in zip(st.columns(2), predictions.items(), strict=True):
        with column:
            show_prediction(name, prediction)

    flagged = [MODEL_NAMES[name] for name, item in predictions.items() if item.flagged]
    if len(flagged) == 2:
        st.info("**Both models agree:** flag this claim for human review.")
    elif not flagged:
        st.info("**Both models agree:** no flag. This does not prove the claim is legitimate.")
    else:
        st.warning(f"**The models disagree:** only the {flagged[0].lower()} flags this claim.")

    st.caption(
        f"Thresholds come from a {metadata['cost_ratio']}:1 cost rule (a missed fraud costs as "
        f"much as {metadata['cost_ratio']} false alarms). That ratio is an assumption."
    )
    with st.expander("What does “near the threshold” mean?"):
        margins = " and ".join(
            f"{item.margin * 100:.0f} points for the {MODEL_NAMES[name].lower()}"
            for name, item in predictions.items()
        )
        st.write(
            f"The probability is close enough to the model's own threshold that retraining on "
            f"slightly different data could change the decision: within {margins}. "
            "Among training claims whose decision changed between cross-validation repeats, "
            "90% had a mean score within that distance."
        )
    with st.expander("How reliable are these probabilities?"):
        logreg, network = cv["models"]["logreg"], cv["models"]["network"]
        st.write(
            f"On average they match the data: the mean prediction is "
            f"{logreg['mean_predicted']:.1%} for logistic regression and "
            f"{network['mean_predicted']:.1%} for the network, and {logreg['fraud_rate']:.1%} of "
            "training claims are fraudulent. Individual values are less exact: mid-range "
            "probabilities tend to be too low."
        )
        st.image(FIGURES_DIR / "calibration.png")


def show_metrics(cv: dict, test: dict) -> None:
    """Metrics read from the files in reports/."""
    settings = cv["settings"]
    st.subheader("How the models compare")
    st.write(
        "The network adds no measurable gain over logistic regression, and a rule based on "
        "incident severity and hobby matches logistic regression in F1 and cost."
    )
    st.markdown(
        f"**Cross-validation** ({settings['repeats']}x{settings['folds']}-fold on "
        f"{settings['claims']} training claims, mean ± SD)"
    )
    rows = {}
    for name, label in MODEL_NAMES.items():
        metrics = cv["models"][name]
        rows[label] = {
            title: f"{metrics[key]['mean']:.3f} ± {metrics[key]['sd']:.3f}"
            for title, key in (("PR-AUC", "pr_auc"), ("F1", "f1"), ("Cost", "cost_per_claim"))
        }
    st.table(pd.DataFrame(rows).T)

    test_settings = test["settings"]
    st.markdown(
        f"**Fixed test split** ({test_settings['claims']} claims, "
        f"{test_settings['frauds']} frauds, 95% bootstrap interval)"
    )
    rows = {}
    for name, label in MODEL_NAMES.items():
        metrics = test["models"][name]
        rows[label] = {
            title: "{:.3f} [{:.2f}, {:.2f}]".format(metrics[key]["value"], *metrics[key]["ci"])
            for title, key in (("PR-AUC", "pr_auc"), ("F1", "f1"), ("Cost", "cost_per_claim"))
        }
    st.table(pd.DataFrame(rows).T)

    sensitivity, hobbies = test["split_sensitivity"]["logreg"], test["high_risk_hobbies"]
    st.caption(
        f"Cost is measured in false alarms per claim; lower is better. The fixed split is "
        f"unusually hard: claims with the hobbies {' and '.join(hobbies['hobbies'])} are "
        f"{hobbies['train']['fraud_rate']:.0%} fraudulent in training but only "
        f"{hobbies['test']['fraud_rate']:.0%} in test. Over {sensitivity['random_splits']} random "
        f"splits, logistic regression averages a PR-AUC of {sensitivity['pr_auc_mean']:.3f}. "
        "PR-AUC understates the rule, which only gives two different scores."
    )


def main() -> None:
    st.set_page_config("Insurance fraud triage", page_icon=":material/fact_check:", layout="wide")
    st.html("<style>.stMainBlockContainer {max-width: 1100px; padding-top: 3rem}</style>")
    if "example" not in st.session_state:
        st.session_state["example"] = next(iter(EXAMPLES))
        apply_example()

    st.title("Insurance fraud triage")
    st.write(
        "Does a neural network earn its complexity over logistic regression? "
        "Describe a claim and compare both models."
    )
    models, metadata = get_models()
    cv, test = get_results()
    form, results = st.columns(2, gap="large")
    with form:
        st.subheader("Claim")
        claim = claim_form(metadata["input_options"])
    with results:
        st.subheader("Predictions")
        show_results(predict_claim(models, metadata, claim), metadata, cv)
        with st.expander("Values sent to the models"):
            values = {LABELS[name]: display(claim[name]) for name in COLUMN_ORDER}
            st.table(pd.Series(values, name="Value"))
    st.divider()
    show_metrics(cv, test)
    st.caption(
        "Educational project on a public sample dataset. Do not use it to reject claims: hobby "
        "is probably an artifact of this dataset and would be unfair in real use. "
        "[Source code](https://github.com/voidholic/insurance-fraud-triage)"
    )


main()
