import pytest

from fraud_triage import data
from fraud_triage.config import FEATURES, SUBGROUP_COLUMNS, TARGET, UNKNOWN


def test_load_claims_cleans_the_raw_file(claims_csv):
    claims = data.load_claims(claims_csv)

    assert list(claims.columns) == [*FEATURES, *SUBGROUP_COLUMNS, TARGET]
    assert set(claims[TARGET]) == {0, 1}
    assert not (claims == "?").any().any()
    assert UNKNOWN in set(claims["collision_type"])


def test_load_claims_rejects_unexpected_labels(tmp_path, raw_claims):
    raw_claims.loc[0, TARGET] = "maybe"
    path = tmp_path / "bad.csv"
    raw_claims.to_csv(path, index=False)

    with pytest.raises(data.DatasetError, match=TARGET):
        data.load_claims(path)


def test_split_is_stratified_reproducible_and_disjoint(claims_csv):
    claims = data.load_claims(claims_csv)
    train, test = data.split_claims(claims)
    train_again, _ = data.split_claims(claims)

    assert train.index.equals(train_again.index)
    assert set(train.index).isdisjoint(test.index)
    assert len(train) + len(test) == len(claims)
    assert train[TARGET].mean() == pytest.approx(test[TARGET].mean(), abs=0.02)


def test_fetch_rejects_a_file_with_the_wrong_checksum(tmp_path, claims_csv):
    destination = tmp_path / "raw" / "insurance_claims.csv"

    with pytest.raises(data.DatasetError, match="Unexpected SHA-256"):
        data.fetch_dataset(destination, url=claims_csv.as_uri())
    assert list(destination.parent.iterdir()) == []


def test_fetch_explains_how_to_download_manually(tmp_path):
    missing = (tmp_path / "missing.csv").as_uri()

    with pytest.raises(data.DatasetError, match="Mendeley"):
        data.fetch_dataset(tmp_path / "insurance_claims.csv", url=missing)
