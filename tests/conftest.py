"""Synthetic claims, so the tests and CI never need the real dataset."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

N_CLAIMS = 300


def make_raw_claims(n: int = N_CLAIMS, seed: int = 0) -> pd.DataFrame:
    """Build random claims in the raw CSV format, with a fraud signal similar to the real one."""
    rng = np.random.default_rng(seed)
    severity = rng.choice(["Major Damage", "Minor Damage", "Total Loss", "Trivial Damage"], n)
    hobbies = rng.choice(["chess", "golf", "reading", "camping"], n)
    fraud_rate = np.where((severity == "Major Damage") | (hobbies == "chess"), 0.65, 0.08)
    return pd.DataFrame(
        {
            "age": rng.integers(19, 65, n),
            "insured_sex": rng.choice(["FEMALE", "MALE"], n),
            "insured_hobbies": hobbies,
            "incident_type": rng.choice(["Parked Car", "Single Vehicle Collision"], n),
            "collision_type": rng.choice(["?", "Front Collision", "Rear Collision"], n),
            "incident_severity": severity,
            "number_of_vehicles_involved": rng.integers(1, 5, n),
            "property_damage": rng.choice(["?", "NO", "YES"], n),
            "bodily_injuries": rng.integers(0, 3, n),
            "witnesses": rng.integers(0, 4, n),
            "police_report_available": rng.choice(["?", "NO", "YES"], n),
            "total_claim_amount": rng.integers(100, 115_000, n),
            "fraud_reported": np.where(rng.random(n) < fraud_rate, "Y", "N"),
            "_c39": np.nan,
        }
    )


@pytest.fixture
def raw_claims() -> pd.DataFrame:
    return make_raw_claims()


@pytest.fixture
def claims_csv(tmp_path: Path, raw_claims: pd.DataFrame) -> Path:
    path = tmp_path / "claims.csv"
    raw_claims.to_csv(path, index=False)
    return path
