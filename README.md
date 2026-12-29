# Insurance fraud triage: neural network vs. logistic regression

![Python 3.12](https://img.shields.io/badge/python-3.12-blue)
![License: MIT](https://img.shields.io/badge/code-MIT-green)
[![CI](https://github.com/voidholic/insurance-fraud-nn-vs-logreg/actions/workflows/ci.yml/badge.svg)](https://github.com/voidholic/insurance-fraud-nn-vs-logreg/actions/workflows/ci.yml)
[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://insurance-fraud-triage.streamlit.app)

**On this dataset, the neural network adds no measurable gain over logistic regression, and two
of the ten features do as well as all of them.**

This project asks whether a small neural network earns its complexity when ranking 1,000 car
insurance claims for human review.

**[Live demo](https://insurance-fraud-triage.streamlit.app)**

![Choosing an example claim in the app until the two models disagree](docs/assets/demo.gif)

## Results

<!-- results:headline -->
| Model | PR-AUC, 5x5 CV | PR-AUC, 300 random splits | PR-AUC, course split | F1, CV | Cost per claim, CV |
| --- | --- | --- | --- | --- | --- |
| Logistic regression | 0.720 ± 0.053 | 0.657 | 0.553 | 0.754 | 0.254 |
| Neural network | 0.709 ± 0.054 | not run | 0.574 | 0.700 | 0.309 |
| Two-feature rule | 0.612 ± 0.035 | 0.606 | 0.581 | 0.755 | 0.249 |
| Dummy (no skill) | 0.247 ± 0.003 | 0.245 | 0.245 | 0.397 | 0.752 |
<!-- /results -->

- **The three PR-AUC columns belong together.** Cross-validation (CV) uses only the 800 training
  claims. The course split is atypical: claims with the hobbies chess and cross-fit are 86%
  fraudulent in training but 47% in test. It was not used for any modeling decision in this
  repository.
  CV is probably optimistic (the features and the rule were chosen beforehand, and those hobbies are
  more predictive in the training part), the course split is pessimistic, and the mean of 300 random
  splits (0.657) is the most neutral estimate.
- **Network vs. logistic regression:** the paired PR-AUC difference is -0.011 (95% CI -0.046 to
  0.024). The network also has a lower F1 and a higher cost.
- **Two features are enough here.** Logistic regression with only incident severity and hobby
  reaches 0.732 in CV. This conclusion is exploratory: both features were identified in a
  preliminary look at all 1,000 claims (see the
  [evaluation protocol](docs/model_card.md#evaluation-protocol)). PR-AUC understates the rule, which
  gives only two different scores, so compare it by F1 and cost.
- **Hobby is a warning sign.** Without it, PR-AUC falls to 0.546. It is probably an artifact of
  this dataset, not a real fraud signal.
- **When the final models disagree** (39 of the 1,000 claims, training ones included), it is always
  the network that flags the claim, because its cost-based threshold is lower (12% vs. 24%).

Cost counts false alarms per claim and assumes that one missed fraud costs as much as five false
alarms. That 5:1 ratio is an assumption, not a figure from an insurer.

![App screenshot with the predictions of both models](docs/assets/app.png)

## How it works

```mermaid
flowchart LR
    A[1,000 claims] --> B[800 training]
    A --> C[200 test: course split]
    B --> D[5x5 cross-validation]
    D --> E[Class weights, epochs<br/>and cost-based thresholds]
    E --> F[Final models]
    F --> G[Streamlit app]
    F --> H[Test metrics with<br/>bootstrap intervals]
    C --> H
```

## Quickstart

Python 3.12 is required. From the repository root:

```
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -r requirements-dev.txt
python -m pip install --no-deps -e .
python -m streamlit run app/streamlit_app.py
```

The app uses the models stored in `models/`, so it does not need the dataset.

## Reproducibility

```
python -m fraud_triage all         # data, models, metrics, figures and the tables above
python -m pytest
```

The first command takes a minute or two on a recent laptop. The dataset is downloaded from a pinned
commit and checked against its SHA-256. Seeds and dependencies are fixed, and a test fails if the
tables in this README stop matching `reports/*.json`. Small differences are possible on other
hardware.

## Limitations

- The dataset is small, its origin is poorly documented and it looks like sample data. The results
  do not generalize to a real portfolio.
- Mid-range probabilities tend to be too low, even without class weights.
- This is an educational triage example. It must never be used to reject claims automatically.

## Learn more

- [Notebook](notebooks/01_model_comparison.ipynb): the full analysis, step by step.
- [Model card](docs/model_card.md): thresholds, calibration, subgroups and ethical risks.
- [Data card](docs/data_card.md): provenance, composition and license of the dataset.
- [Changelog](CHANGELOG.md)

## Author & academic context

**Efraín Brito**

Originally submitted as a three-person course project (Artificial Intelligence, PUCE, Prof. Henry Roa, 2026-2; publication authorized by the instructor). This repository is an independent rebuild: I designed the analysis, made the modeling decisions, and directed and verified the implementation, which was written with Claude Code as a coding assistant.

## License

The code is under the [MIT License](LICENSE). The dataset is not included. It is published on
Mendeley Data under CC BY 4.0; its original provenance is unclear (see
[data/README.md](data/README.md)).
