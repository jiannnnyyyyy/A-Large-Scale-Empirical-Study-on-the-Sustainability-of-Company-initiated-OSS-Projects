# Anonymous rebuttal supplement

This addendum collects the existing and added evidence for the reviewer response. Start with [CLAIM_EVIDENCE_INDEX.md](CLAIM_EVIDENCE_INDEX.md) for the question-by-question file map, supported numbers and remaining qualifications. Model outputs and sampling/statistical audits are preserved; H1 and motivation annotation result tables are intentionally omitted from this package version.

## Contents

| Folder | Materials |
|---|---|
| `data/rq3_temporal_landmark/` | 12/24/36-month features, corrected labels, feature list and temporal/identity audits |
| `results/rq3_temporal_landmark/` | All model scores, fold/company compositions, fold scores, OOF predictions, leave-one-company-out predictions, company metrics and bootstrap intervals |
| `data/sampling/` | Candidate/group audits, 980 automatic and 108 manual lists, 23 review decisions and nine additions |
| `annotation/` | Prompt copies, model-setting references, and model-call scripts; annotation result tables are omitted |
| `data/h3/`, `results/h3/` | Revised dominance-share Mann–Whitney evidence |
| `data/h4/`, `results/h4/` | Original, early and annualized collaboration analyses, with separate definitions |
| `results/outcome_sensitivity/` | Author-reported threshold/maintenance aggregates, successor scenarios and exact label transitions |
| `results/rq3_shap/` | Original full-history HistGB SHAP values, rankings and figures; separate from early prediction |
| `results/statistical_inference/cox/`, `results/h5/` | Clearly labeled original analysis snapshots; not revised temporal evidence |
| `scripts/` | Anonymized source snapshots, including selection, feature building and model fitting |
| `metadata/` | Settings, manifests and complete file checksums |

## Prediction scope

The rerun uses the same 1,012 projects in each window. Monthly behavioral features and retention follow-up stay within the first 12, 24 or 36 calendar months after project creation. Motivation is treated as project-level fixed coding; the historical availability of other static metadata has not independently been established. This is fixed-endpoint classification of the full cohort, not a risk-set survival analysis conditional on being alive at the landmark.

The corrected endpoint contains 402 active and 610 inactive labels, including retrospective multisignal/successor evidence, some from 2026. It is distinct from the 334/678 primary commit-only endpoint and the author-reported 397/615 any-2025-activity sensitivity. See `results/outcome_sensitivity/README.md`.

Company-grouped outer folds keep companies disjoint; the same five assignments are used across windows. Leave-one-company-out holds out each of 12 companies. The chosen models are descriptive winners of grouped OOF evaluation; no independent final test set or repeated random group-assignment analysis is claimed. Confidence intervals resample company clusters in the saved predictions (2,000 replicates); they do not retrain models or capture model-selection uncertainty. Small and single-class companies constrain interpretation; AUC/AP are omitted by the reporting convention for single-class companies, while Brier is retained.

## Annotation and sampling scope

H1 and motivation annotation result tables are omitted from this package version. Prompt specifications and model-call scripts remain in `annotation/` and `scripts/`; the current package does not claim to release annotation agreement or disagreement-resolution records.

The sampling audits reproduce 1,769 candidates -> 1,089 groups -> 980 high-confidence selections plus 23 reviewed retains/replacements -> 1,003 -> nine additions -> 1,012. The 108 manual cases form a parallel review branch; 1,089 is not a rounded 980+108. See `data/sampling/README.md` for the one additional filtered group, historical metadata limitations and repository-name mappings.

## Verification and reproduction

From any working directory:

```bash
python /path/to/rebuttal_supplement/reproduce/verify_package.py
```

The verifier checks file coverage/hashes, cohort/label alignment, fold disjointness, pooled and per-company metrics, uncertainty point estimates, H3/H4 statistics, SHAP summaries and sensitivity arithmetic. It does not check omitted annotation-result files. It does not verify unavailable raw GitHub histories, historical collection dates, missing annotation logs or the scientific validity of unresolved source assumptions.

`reproduce/recompute_company_uncertainty.py` additionally replays the company bootstrap from saved predictions without fitting models. See `reproduce/README.md` and `reproduce/requirements.txt`. Source training snapshots may still require the original directory layout, raw data and external credentials; they are not described as turnkey collection scripts. No credentials are intentionally included. File hashes establish integrity, not independent evidence provenance.
