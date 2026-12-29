from fraud_triage.config import DOCUMENTS
from fraud_triage.report import BLOCK, render


def test_document_tables_match_the_results_files():
    for path in DOCUMENTS:
        text = path.read_text(encoding="utf-8")
        assert BLOCK.search(text)
        assert render(text) == text, (
            f"{path.name} is outdated: run `python -m fraud_triage evaluate`"
        )
