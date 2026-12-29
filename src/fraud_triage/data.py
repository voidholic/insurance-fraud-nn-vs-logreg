"""Download, verify, load and split the insurance claims dataset."""

import hashlib
import shutil
import urllib.request
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from fraud_triage.config import (
    FEATURES,
    NUMERIC_FEATURES,
    RAW_DATA_PATH,
    SEED,
    SUBGROUP_COLUMNS,
    TARGET,
    TEST_SIZE,
    UNKNOWN,
)

# Pinned to a commit so that the file cannot change underneath the project.
DATA_URL = (
    "https://raw.githubusercontent.com/mwitiderrick/insurancedata/"
    "da55cd3aed3b29377049d2543154f62858264e18/insurance_claims.csv"
)
CANONICAL_SHA256 = "309dae61bc98a5b3f5d137d922fe47ecf1aef1f522e0a2de373b2b21eb2b7b36"
# Same 1,000 rows, plus an empty trailing column named "_c39".
VARIANT_SHA256 = "be11b9370c0cda353a4519832803d07bb90a494e91dfd9d56a85aa4093ba5378"
ACCEPTED_SHA256 = {CANONICAL_SHA256, VARIANT_SHA256}

MANUAL_DOWNLOAD_HELP = (
    "Download insurance_claims.csv manually from Mendeley Data "
    "(https://doi.org/10.17632/992mh7dk9y.2) and save it as data/raw/insurance_claims.csv."
)


class DatasetError(RuntimeError):
    """The dataset is missing, could not be downloaded or is not the expected file."""


def sha256_of(path: Path) -> str:
    """Return the SHA-256 hex digest of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_checksum(path: Path) -> None:
    """Raise DatasetError unless the file is one of the two known copies of the dataset."""
    digest = sha256_of(path)
    if digest not in ACCEPTED_SHA256:
        raise DatasetError(
            f"Unexpected SHA-256 for {path.name}: {digest}. "
            f"Expected {CANONICAL_SHA256}. Delete the file and try again."
        )


def fetch_dataset(destination: Path = RAW_DATA_PATH, url: str = DATA_URL) -> Path:
    """Download the dataset unless a verified copy already exists, and return its path."""
    if destination.exists():
        verify_checksum(destination)
        return destination

    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".part")
    try:
        with urllib.request.urlopen(url, timeout=30) as response, partial.open("wb") as file:
            shutil.copyfileobj(response, file)
        verify_checksum(partial)
        partial.replace(destination)
    except OSError as error:
        raise DatasetError(f"Could not download {url}: {error}. {MANUAL_DOWNLOAD_HELP}") from error
    finally:
        partial.unlink(missing_ok=True)
    return destination


def load_claims(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Load the columns used by the project, with a 0/1 target and explicit unknown values.

    Selecting columns by name also drops the empty "_c39" column found in some copies.
    """
    if not path.exists():
        raise DatasetError(f"{path} not found. Run `python -m fraud_triage data` first.")

    raw = pd.read_csv(path)
    columns = [*FEATURES, *SUBGROUP_COLUMNS, TARGET]
    missing = sorted(set(columns) - set(raw.columns))
    if missing:
        raise DatasetError(f"Missing columns: {', '.join(missing)}")

    claims = raw[columns].replace("?", UNKNOWN)
    claims[TARGET] = claims[TARGET].map({"N": 0, "Y": 1})
    if claims.isna().any().any():
        invalid = claims.columns[claims.isna().any()].tolist()
        raise DatasetError(f"Missing or unexpected values in: {', '.join(invalid)}")
    # Same dtype for every numeric input, whatever the source file looks like.
    claims[NUMERIC_FEATURES] = claims[NUMERIC_FEATURES].astype("float64")
    return claims


def split_claims(claims: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the stratified 80/20 train and test sets."""
    train, test = train_test_split(
        claims, test_size=TEST_SIZE, stratify=claims[TARGET], random_state=SEED
    )
    return train, test
