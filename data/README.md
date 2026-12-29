# Data

The dataset is **not** stored in this repository. Download and verify it with:

```
python -m fraud_triage data
```

The command saves `data/raw/insurance_claims.csv` (ignored by git) and fails if the
SHA-256 does not match one of the two known copies:

| Copy | SHA-256 |
|---|---|
| GitHub (canonical, 39 columns) | `309dae61bc98a5b3f5d137d922fe47ecf1aef1f522e0a2de373b2b21eb2b7b36` |
| Variant with an extra empty `_c39` column | `be11b9370c0cda353a4519832803d07bb90a494e91dfd9d56a85aa4093ba5378` |

Apart from the empty column, both files contain identical values. The loader ignores `_c39`.

If the download is unavailable, get `insurance_claims.csv` from Mendeley Data (link below)
and save it as `data/raw/insurance_claims.csv`. The same checksum verification applies.

## Provenance and attribution

- **Dataset record:** Abdelrahim Aqqad, *insurance_claims*, Mendeley Data, V2,
  DOI [10.17632/992mh7dk9y.2](https://doi.org/10.17632/992mh7dk9y.2), licensed under
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- **Source cited by Mendeley, used by the download command:**
  [mwitiderrick/insurancedata](https://github.com/mwitiderrick/insurancedata).
- **Kaggle mirror:** [mexwell/insurance-claims](https://www.kaggle.com/datasets/mexwell/insurance-claims).

**Changes made here:** a subset of columns is used, `?` becomes `Unknown` and the target is
mapped to 0/1. The raw file itself is never modified.

**Provenance warning:** the original source is not fully documented. The Mendeley record says
the claims come from "various insurance providers" but names none. The data is also attributed
to an Oracle blog post that is no longer online, and it looks like a sample dataset rather
than real claims from an insurer. Results should not be generalized to real portfolios.

## License

The dataset is not covered by this repository's MIT license, which applies only to the code.
