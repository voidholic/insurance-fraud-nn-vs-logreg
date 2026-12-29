# Model card: insurance fraud triage

Structure based on Mitchell et al., [Model Cards for Model Reporting](https://arxiv.org/abs/1810.03993).
The tables are generated from `reports/*.json`.

## Model details

- **Author:** Efraín Brito. **Version:** 1.0.0. **License:** MIT (code).
- **Logistic regression:** scikit-learn, default L2 regularization (C = 1).
- **Neural network:** Keras, 42 inputs, dense layers of 16 and 8 ReLU units, sigmoid output, Adam,
  batches of 32, 35 epochs.
- **Two-feature rule (reference):** flags a claim if its incident severity or the insured person's
  hobby has a fraud rate of at least 50% in the training data (minimum 10 claims). In the final
  model: Major Damage, chess or cross-fit.
- **Inputs:** six categorical features (incident severity, hobby, incident type, collision type,
  property damage, police report) and four numeric ones (claim amount, witnesses, bodily injuries,
  vehicles involved).
- **Output:** estimated probability of fraud, compared with a threshold for each model.

## Intended use

- **Intended:** learning and demonstration. The models show how claims could be ranked for human
  review and how to test whether a complex model is worth it.
- **Out of scope:** any real decision about a claim or a person. The models must never reject,
  delay or reduce a claim automatically.

## Evaluation protocol

- **Main evaluation:** 5x5 repeated stratified cross-validation (CV) on the 800 training claims.
  Class weights, epochs and thresholds were decided there.
- **Differences between models:** paired by fold, with Nadeau-Bengio corrected 95% intervals,
  because the folds share training data.
- **Fixed split of the course:** 200 claims, 49 of them fraudulent, with 2,000 bootstrap samples.
  It was not used for any modeling decision in this repository. It is not an untouched test set:
  its results had been seen in the original course project and in a preliminary review.
- **Choice of the two-feature rule:** severity and hobby stood out in a preliminary look at all 1,000
  claims, including the course split. The high-risk categories are learned inside each training
  fold, but the choice of those two features is not independent of the test data.
- **Feature selection:** the ten features come from the course project, which chose them by
  importance on the same training split. CV does not repeat that step, so it may be slightly
  optimistic.

## Performance

<!-- results:headline -->
| Model | PR-AUC, 5x5 CV | PR-AUC, 300 random splits | PR-AUC, course split | F1, CV | Cost per claim, CV |
| --- | --- | --- | --- | --- | --- |
| Logistic regression | 0.720 ± 0.053 | 0.657 | 0.553 | 0.754 | 0.254 |
| Neural network | 0.709 ± 0.054 | not run | 0.574 | 0.700 | 0.309 |
| Two-feature rule | 0.612 ± 0.035 | 0.606 | 0.581 | 0.755 | 0.249 |
| Dummy (no skill) | 0.247 ± 0.003 | 0.245 | 0.245 | 0.397 | 0.752 |
<!-- /results -->

The network and logistic regression are tied in PR-AUC: the difference is -0.011 (95% CI -0.046 to
0.024). The network has a lower F1 (-0.054, CI -0.083 to -0.025) and a higher cost (+0.056, CI 0.003
to 0.108).

**Course split, with 95% bootstrap intervals:**

<!-- results:test -->
| Model | PR-AUC | Recall | Precision | F1 | Brier | Cost per claim |
| --- | --- | --- | --- | --- | --- | --- |
| Logistic regression | 0.553 [0.46, 0.70] | 0.857 [0.76, 0.94] | 0.636 [0.56, 0.73] | 0.730 [0.66, 0.80] | 0.129 [0.10, 0.16] | 0.295 [0.18, 0.42] |
| Neural network | 0.574 [0.48, 0.71] | 0.878 [0.78, 0.96] | 0.537 [0.47, 0.62] | 0.667 [0.60, 0.74] | 0.129 [0.10, 0.16] | 0.335 [0.23, 0.46] |
| Two-feature rule | 0.581 [0.50, 0.68] | 0.857 [0.76, 0.94] | 0.636 [0.56, 0.73] | 0.730 [0.66, 0.81] | 0.110 [0.08, 0.14] | 0.295 [0.18, 0.42] |
<!-- /results -->

The course split is atypical. Claims with the hobbies chess and cross-fit are 86% fraudulent in
training (66 claims) but 47% in test (15 claims). Only 1.7% of 300 random splits give logistic
regression a PR-AUC this low; their mean is 0.657. The CV figure (0.720) is therefore optimistic and
the course split pessimistic. The network was not run on the random splits.

**Continuity with the course:** logistic regression in its course setup (class weights, threshold
0.5) gives a recall of 0.857 and a precision of 0.636 on this split. The final model, without class
weights and with a cost-based threshold, gives the same two values. The network results are not
comparable with the course ones, because it now trains on 800 claims instead of 640.

## Thresholds and cost assumption

The thresholds minimize the cost of the out-of-fold predictions. The base case assumes that one
missed fraud costs as much as five false alarms. **This 5:1 ratio is an assumption, not a figure
from an insurer.** At 5:1, the thresholds are 24% for logistic regression, 12% for the network and
34% for the rule. The metrics in this table come from CV; each fold uses a threshold chosen on the
other folds.

<!-- results:cost -->
| Cost ratio | Model | Final threshold | Recall | Precision | Cost per claim |
| --- | --- | --- | --- | --- | --- |
| 3:1 | Logistic regression | 0.24 | 89% | 66% | 0.197 |
| 3:1 | Neural network | 0.23 | 85% | 63% | 0.242 |
| 3:1 | Two-feature rule | 0.34 | 89% | 66% | 0.196 |
| 5:1 | Logistic regression | 0.24 | 89% | 66% | 0.254 |
| 5:1 | Neural network | 0.12 | 88% | 58% | 0.309 |
| 5:1 | Two-feature rule | 0.34 | 89% | 66% | 0.249 |
| 10:1 | Logistic regression | 0.19 | 89% | 64% | 0.397 |
| 10:1 | Neural network | 0.12 | 89% | 57% | 0.435 |
| 10:1 | Two-feature rule | 0.34 | 89% | 66% | 0.380 |
<!-- /results -->

**Disagreements:** the final models disagree on 39 of the 1,000 claims (800 of them used for
training), and it is always the network that flags. Its lower threshold explains it: if both used
24%, they would disagree on 20 claims, 13 flagged only by logistic regression and 7 only by the
network.

**Near the threshold:** the app warns when a probability is within 7 points of the model's
threshold. The margin is the 90th percentile of the distance to the threshold among the training
claims whose decision changes between CV repeats. For logistic regression it rests on **only 11
claims**, so it is a rough guide; for the network, on 123.

## Calibration

<!-- results:calibration -->
| Model | Class weights | PR-AUC | Brier (lower is better) | Mean prediction |
| --- | --- | --- | --- | --- |
| Logistic regression | no | 0.720 ± 0.053 | 0.103 ± 0.009 | 24.6% |
| Logistic regression | yes | 0.710 ± 0.048 | 0.118 ± 0.012 | 36.3% |
| Neural network | no | 0.709 ± 0.054 | 0.108 ± 0.009 | 23.7% |
| Neural network | yes | 0.705 ± 0.057 | 0.121 ± 0.013 | 33.7% |
<!-- /results -->

Class weights leave PR-AUC practically unchanged and worsen the probabilities: the real fraud rate
is 24.8%. The final models do not use them, and the cost-based threshold handles the class
imbalance. Calibration is still imperfect: mid-range probabilities tend to be too low.

![Reliability curves with and without class weights](../reports/figures/calibration.png)

## Ablation

PR-AUC in CV (mean ± SD):

<!-- results:ablation -->
| Features | Logistic regression | Neural network |
| --- | --- | --- |
| All 10 features | 0.720 ± 0.053 | 0.709 ± 0.054 |
| Severity and hobby only | 0.732 ± 0.057 | 0.735 ± 0.063 |
| All except hobby | 0.546 ± 0.062 | 0.531 ± 0.062 |
<!-- /results -->

The other eight features add no measurable gain to incident severity and hobby. Removing hobby costs
about 0.17 points of PR-AUC in both models.

## Subgroups

First CV repeat, with 95% Wilson intervals. Sex and age are not model inputs.

<!-- results:subgroups -->
| Model | Group | Claims | Frauds | Recall | False positive rate |
| --- | --- | --- | --- | --- | --- |
| Logistic regression | sex: female | 426 | 105 | 87% [79%, 92%] | 14% [11%, 18%] |
| Logistic regression | sex: male | 374 | 93 | 92% [85%, 96%] | 16% [12%, 20%] |
| Neural network | sex: female | 426 | 105 | 82% [73%, 88%] | 21% [17%, 26%] |
| Neural network | sex: male | 374 | 93 | 89% [81%, 94%] | 21% [17%, 26%] |
| Logistic regression | age: under 30 | 125 | 31 | 87% [71%, 95%] | 16% [10%, 25%] |
| Logistic regression | age: 30-39 | 314 | 78 | 88% [80%, 94%] | 14% [10%, 19%] |
| Logistic regression | age: 40-49 | 261 | 59 | 88% [77%, 94%] | 13% [9%, 18%] |
| Logistic regression | age: 50 and over | 100 | 30 | 97% [83%, 99%] | 20% [12%, 31%] |
| Neural network | age: under 30 | 125 | 31 | 81% [64%, 91%] | 20% [13%, 29%] |
| Neural network | age: 30-39 | 314 | 78 | 85% [75%, 91%] | 22% [17%, 27%] |
| Neural network | age: 40-49 | 261 | 59 | 85% [73%, 92%] | 18% [13%, 24%] |
| Neural network | age: 50 and over | 100 | 30 | 93% [79%, 98%] | 29% [19%, 40%] |
<!-- /results -->

The recall intervals overlap in every comparison, but this does **not** show that the models are
fair. The groups are small (30 or 31 frauds in the youngest and oldest bands), so only large
differences could be detected. Income, location and other relevant attributes were not studied.

## Ethical considerations

- **Hobby is the main risk.** Chess and cross-fit concentrate fraud in this dataset, probably as an
  artifact of how the data was made. Using a hobby to investigate a real person would be arbitrary
  and unfair, and it could act as a proxy for protected attributes. It is kept here because the
  results cannot be understood without it.
- **False alarms affect people.** In CV, about a third of the claims flagged by logistic regression
  and about 40% of those flagged by the network are legitimate.
- **No flag does not mean no fraud.** Both models miss some fraudulent claims.

## Limitations

- 1,000 claims, with poorly documented origin. See the [data card](data_card.md).
- No external or temporal validation.
- The app only accepts values seen in training for each incident type.
