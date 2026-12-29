"""Write the result tables of the README and the model card from the JSON files.

Each table sits between `<!-- results:name -->` and `<!-- /results -->`, so the documents
never contain a table that was typed by hand.
"""

import json
import re

from fraud_triage.config import CV_RESULTS_PATH, DOCUMENTS, TEST_RESULTS_PATH

NAMES = {
    "logreg": "Logistic regression",
    "network": "Neural network",
    "rule": "Two-feature rule",
    "dummy": "Dummy (no skill)",
}
BLOCK = re.compile(r"(<!-- results:(\w+) -->\n).*?(<!-- /results -->)", re.DOTALL)


def markdown_table(header: list[str], rows: list[list[str]]) -> str:
    lines = [header, ["---"] * len(header), *rows]
    return "".join(f"| {' | '.join(line)} |\n" for line in lines)


def _mean_sd(metric: dict) -> str:
    return f"{metric['mean']:.3f} ± {metric['sd']:.3f}"


def _value_ci(metric: dict) -> str:
    return f"{metric['value']:.3f} [{metric['ci'][0]:.2f}, {metric['ci'][1]:.2f}]"


def _share_ci(value: float, ci: list[float]) -> str:
    return f"{value:.0%} [{ci[0]:.0%}, {ci[1]:.0%}]"


def headline_table(cv: dict, test: dict) -> str:
    """PR-AUC under three protocols, plus F1 and cost in cross-validation."""
    splits = test["split_sensitivity"]
    rows = []
    for name, label in NAMES.items():
        metrics = cv["models"][name]
        if name in splits:
            random_mean = f"{splits[name]['pr_auc_mean']:.3f}"
            fixed = splits[name]["fixed_split_pr_auc"]
        else:
            random_mean, fixed = "not run", test["models"][name]["pr_auc"]["value"]
        rows.append(
            [
                label,
                _mean_sd(metrics["pr_auc"]),
                random_mean,
                f"{fixed:.3f}",
                f"{metrics['f1']['mean']:.3f}",
                f"{metrics['cost_per_claim']['mean']:.3f}",
            ]
        )
    count = splits["logreg"]["random_splits"]
    header = ["Model", "PR-AUC, 5x5 CV", f"PR-AUC, {count} random splits"]
    header += ["PR-AUC, course split", "F1, CV", "Cost per claim, CV"]
    return markdown_table(header, rows)


def test_table(cv: dict, test: dict) -> str:
    keys = ["pr_auc", "recall", "precision", "f1", "brier", "cost_per_claim"]
    rows = [
        [NAMES[name], *(_value_ci(test["models"][name][key]) for key in keys)]
        for name in ("logreg", "network", "rule")
    ]
    return markdown_table(
        ["Model", "PR-AUC", "Recall", "Precision", "F1", "Brier", "Cost per claim"], rows
    )


def calibration_table(cv: dict, test: dict) -> str:
    rows = []
    for name in ("logreg", "network"):
        for suffix, label in (("", "no"), ("_weighted", "yes")):
            metrics = cv["models"][name + suffix]
            cells = [NAMES[name], label, _mean_sd(metrics["pr_auc"]), _mean_sd(metrics["brier"])]
            rows.append([*cells, f"{metrics['mean_predicted']:.1%}"])
    return markdown_table(
        ["Model", "Class weights", "PR-AUC", "Brier (lower is better)", "Mean prediction"], rows
    )


def ablation_table(cv: dict, test: dict) -> str:
    feature_sets = {
        "": "All 10 features",
        "_two_features": "Severity and hobby only",
        "_no_hobbies": "All except hobby",
    }
    rows = [
        [
            label,
            *(_mean_sd(cv["models"][name + suffix]["pr_auc"]) for name in ("logreg", "network")),
        ]
        for suffix, label in feature_sets.items()
    ]
    return markdown_table(["Features", "Logistic regression", "Neural network"], rows)


def cost_table(cv: dict, test: dict) -> str:
    rows = []
    for ratio, models in cv["cost_sensitivity"].items():
        for name in ("logreg", "network", "rule"):
            item = models[name]
            rows.append(
                [
                    f"{ratio}:1",
                    NAMES[name],
                    f"{item['threshold']:.2f}",
                    f"{item['recall']:.0%}",
                    f"{item['precision']:.0%}",
                    f"{item['cost_per_claim']:.3f}",
                ]
            )
    return markdown_table(
        ["Cost ratio", "Model", "Final threshold", "Recall", "Precision", "Cost per claim"], rows
    )


def subgroup_table(cv: dict, test: dict) -> str:
    def order(item: dict) -> tuple:
        return item["attribute"] == "age", item["model"], item["group"] != "under 30"

    rows = [
        [
            NAMES[item["model"]],
            f"{item['attribute']}: {item['group'].lower()}",
            str(item["claims"]),
            str(item["frauds"]),
            _share_ci(item["recall"], item["recall_ci"]),
            _share_ci(item["false_positive_rate"], item["false_positive_rate_ci"]),
        ]
        for item in sorted(cv["subgroups"], key=order)
        if item["model"] != "rule"
    ]
    return markdown_table(
        ["Model", "Group", "Claims", "Frauds", "Recall", "False positive rate"], rows
    )


TABLES = {
    "headline": headline_table,
    "test": test_table,
    "calibration": calibration_table,
    "ablation": ablation_table,
    "cost": cost_table,
    "subgroups": subgroup_table,
}


def render(text: str) -> str:
    """Return a document with every marked table rebuilt from the JSON files."""
    cv, test = (
        json.loads(path.read_text(encoding="utf-8"))
        for path in (CV_RESULTS_PATH, TEST_RESULTS_PATH)
    )
    return BLOCK.sub(lambda match: match[1] + TABLES[match[2]](cv, test) + match[3], text)


def update_documents() -> None:
    """Refresh the tables of every document in place."""
    for path in DOCUMENTS:
        text = path.read_text(encoding="utf-8")
        path.write_text(render(text), encoding="utf-8", newline="\n")
