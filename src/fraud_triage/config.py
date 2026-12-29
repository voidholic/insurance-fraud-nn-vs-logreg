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

# The two features used by the simple rule and by the smallest ablation.
RULE_FEATURES = ["incident_severity", "insured_hobbies"]

# Neural network training.
EPOCHS = 35
BATCH_SIZE = 32
EPOCH_CHECK = [20, 35, 50]

# Repeated stratified cross-validation, on the training set only.
CV_FOLDS = 5
CV_REPEATS = 5

# Assumption, not a figure from an insurer: one missed fraud costs as much as this many
# false alarms. The other ratios are used for the sensitivity analysis.
COST_RATIO = 5
COST_RATIOS = [3, 5, 10]

BOOTSTRAP_SAMPLES = 2000
# Random 80/20 splits used to check how typical the fixed test set is.
RANDOM_SPLITS = 300

MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
OOF_PATH = REPORTS_DIR / "oof_predictions.parquet"
CV_RESULTS_PATH = REPORTS_DIR / "cv_results.json"
TEST_RESULTS_PATH = REPORTS_DIR / "test_results.json"
DOCUMENTS = [PROJECT_ROOT / "README.md", PROJECT_ROOT / "docs" / "model_card.md"]
