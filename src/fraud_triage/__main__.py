"""Command line entry point: python -m fraud_triage <command>."""

import argparse
import sys

from fraud_triage.config import CV_REPEATS, FIGURES_DIR, MODELS_DIR, OOF_PATH
from fraud_triage.data import DatasetError, fetch_dataset, load_claims, split_claims


def run_data() -> None:
    """Fetch and verify the dataset, then print a short summary."""
    path = fetch_dataset()
    claims = load_claims(path)
    print(f"Dataset ready: {path.name} ({len(claims)} claims, SHA-256 verified)")


def run_train() -> None:
    """Cross-validate on the training set, choose thresholds and fit the final models."""
    from fraud_triage.train import run_training
    from fraud_triage.validation import MAIN_MODELS

    train, _ = split_claims(load_claims())
    print(f"Cross-validating on {len(train)} claims ({CV_REPEATS} repeats)...")
    results = run_training(train)
    for name in MAIN_MODELS:
        score = results["models"][name]["pr_auc"]
        print(f"  {name:<8} PR-AUC {score['mean']:.3f} (SD {score['sd']:.3f})")


def run_evaluate() -> None:
    """Evaluate the saved models on the test set and draw the figures."""
    if not (OOF_PATH.exists() and (MODELS_DIR / "metadata.json").exists()):
        raise DatasetError("Trained models not found. Run `python -m fraud_triage train` first.")
    import pandas as pd

    from fraud_triage.evaluate import run_evaluation
    from fraud_triage.plots import save_figures
    from fraud_triage.report import update_documents

    train, test = split_claims(load_claims())
    results = run_evaluation(train, test)
    for name, metrics in results["models"].items():
        low, high = metrics["pr_auc"]["ci"]
        print(f"  {name:<8} test PR-AUC {metrics['pr_auc']['value']:.3f} [{low:.3f}, {high:.3f}]")
    figures = save_figures(pd.read_parquet(OOF_PATH))
    print(f"Saved {len(figures)} figures in {FIGURES_DIR.name}/")
    update_documents()
    print("Updated the result tables in README.md and docs/model_card.md")


def run_all() -> None:
    """Regenerate models, metrics and figures from scratch."""
    run_data()
    run_train()
    run_evaluate()


COMMANDS = {"data": run_data, "train": run_train, "evaluate": run_evaluate, "all": run_all}


def main() -> int:
    parser = argparse.ArgumentParser(prog="fraud_triage", description=__doc__)
    parser.add_argument("command", choices=COMMANDS)
    arguments = parser.parse_args()
    try:
        COMMANDS[arguments.command]()
    except DatasetError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
