"""Command line entry point: python -m fraud_triage <command>."""

import argparse
import sys

from fraud_triage.data import DatasetError, fetch_dataset, load_claims


def run_data() -> None:
    """Fetch and verify the dataset, then print a short summary."""
    path = fetch_dataset()
    claims = load_claims(path)
    print(f"Dataset ready: {path.name} ({len(claims)} claims, SHA-256 verified)")


COMMANDS = {"data": run_data}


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
