# Data card: insurance claims dataset

Structure based on Gebru et al., [Datasheets for Datasets](https://arxiv.org/abs/1803.09010).
"Unknown" means that the available sources do not document it.

## Motivation

- **Purpose, creators and funding:** unknown. The dataset is widely used in tutorials on fraud
  detection.
- **Use in this project:** comparing models of different complexity for educational purposes.

## Composition

- **Instances:** 1,000 car insurance claims, one per row, with 39 columns. 247 are labeled as fraud
  (24.7%).
- **Period:** incidents dated from January 1 to March 1, 2015, in seven US states.
- **Columns used:** ten features, the target (`fraud_reported`), and `insured_sex` and `age`, which
  are used only for the subgroup check.
- **Missing values,** marked as `?`: `collision_type` (178), `property_damage` (360) and
  `police_report_available` (343). All the missing collision types belong to parked cars and
  thefts.
- **Personal information:** the file has fields such as policy number, ZIP code, occupation and
  incident address. It is unknown whether they describe real people. This project does not use
  them.
- **Known anomaly:** the fraud rate is 83% for chess (46 claims) and 74% for cross-fit (35), while
  no other hobby exceeds 31%. There is no plausible reason for it, so it is probably an artifact.

## Collection process

- **Source of the claims:** the Mendeley record says they come from "various insurance providers"
  but names none.
- **Other attributions:** an Oracle blog post that is no longer online.
- **Sampling, consent and labeling:** unknown. It is not documented how a claim was confirmed as
  fraud.
- The data looks like a sample dataset rather than real claims, but this could not be confirmed.

## Preprocessing

- `?` becomes `Unknown`, an explicit category.
- The target is mapped from `N`/`Y` to 0/1.
- An empty column (`_c39`), present in some copies, is ignored.
- Encoding and scaling are fitted inside each training fold, never on validation or test data.
- The raw file is never modified.

## Uses

- **Suitable:** teaching, method comparison and demonstrations.
- **Not suitable:** training or validating a system for real claims, or drawing conclusions about
  people, hobbies or insurers.

## Distribution

- **Record:** Abdelrahim Aqqad, *insurance_claims*, Mendeley Data, V2,
  DOI [10.17632/992mh7dk9y.2](https://doi.org/10.17632/992mh7dk9y.2), under
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- **Download used here:** a pinned commit of
  [mwitiderrick/insurancedata](https://github.com/mwitiderrick/insurancedata), verified with
  SHA-256.
- The CSV is not included in this repository. See [data/README.md](../data/README.md).

## Maintenance

No maintenance plan is known. The pinned commit and the checksum protect this project from changes
in the source file.
