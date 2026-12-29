"""Paths, column names and constants shared by the whole project."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "insurance_claims.csv"

SEED = 42
TEST_SIZE = 0.2

TARGET = "fraud_reported"
CATEGORICAL_FEATURES = [
    "incident_severity",
    "insured_hobbies",
    "incident_type",
    "collision_type",
    "property_damage",
    "police_report_available",
]
NUMERIC_FEATURES = [
    "total_claim_amount",
    "witnesses",
    "bodily_injuries",
    "number_of_vehicles_involved",
]
FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES

# Kept only for the subgroup check. Never used as model inputs.
SUBGROUP_COLUMNS = ["insured_sex", "age"]

UNKNOWN = "Unknown"
