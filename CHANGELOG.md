# Changelog

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [1.0.0] - 2026-12-29

First public version: an independent rebuild of a course project.

### Added

- Dataset download from a pinned commit, with SHA-256 verification.
- Dummy, two-feature rule, logistic regression and neural network, compared with 5x5 repeated
  cross-validation and paired intervals.
- Cost-based thresholds, calibration and ablation analyses, subgroup checks and a sensitivity
  analysis of the test split.
- Streamlit app that compares both models on one claim ([live demo](https://insurance-fraud-triage.streamlit.app)).
- Executed notebook, model card and data card.
- `python -m fraud_triage all`, which regenerates models, metrics, figures and result tables.

### Changed from the course version

- The network trains on all 800 training claims instead of 640.
- The final models do not use class weights.
- Thresholds come from a 5:1 cost assumption instead of a fixed 0.5.
- PR-AUC in cross-validation replaces F1 on a single test split as the main metric.
