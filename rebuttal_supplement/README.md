# Anonymous rebuttal supplement

This addendum collects the existing and added evidence for the reviewer response. Start with [CLAIM_EVIDENCE_INDEX.md](CLAIM_EVIDENCE_INDEX.md) for the question-by-question file map, supported numbers and remaining qualifications. Model outputs and sampling/statistical audits are preserved; H1 and motivation annotation result tables are intentionally omitted from this package version.

## Contents

| Folder | Materials |
|---|---|
| `data/rq3_temporal_landmark/` | 12/24/36-month features, corrected labels, feature list and temporal/identity audits |
| `data/sampling/` | Candidate/group audits, 980 automatic and 108 manual lists, 23 review decisions and nine additions |
| `annotation/` | Prompt copies, model-setting references, and model-call scripts; annotation result tables are omitted |
| `data/h3/`, `results/h3/` | Revised dominance-share Mann–Whitney evidence |
| `data/h4/`, `results/h4/` | Original, early and annualized collaboration analyses, with separate definitions |
| `scripts/` | Anonymized source snapshots, including selection, feature building and model fitting |

# Claim-to-evidence index

This index is the audit map for the pasted rebuttal. Numbers marked as aggregate are preserved from the working draft and are not presented as row-level re-computations.

| Rebuttal claim | Evidence in this package | Qualification |
|---|---|---|
| 12/24/36-month temporal RQ3 rerun; 402 active / 610 inactive | `data/rq3_temporal_landmark/features.csv`, `final_label_table.csv`, `results/rq3_temporal_landmark/model_performance.csv`, `validation.json` | Corrected endpoint includes successor/multisignal evidence, including some 2026 evidence; it is not a pure 2025-activity label. |
| Grouped-fold company composition | `results/rq3_temporal_landmark/fold_composition.csv` | Same five company assignments across windows. |
| LOO, per-company results, uncertainty | `leave_one_company_out_predictions.csv`, `leave_one_company_out_fold_metrics.csv`, `company_level_performance.csv`, `uncertainty_intervals.csv` | Company-cluster bootstrap intervals do not include model-selection uncertainty; single-class company AUC/AP are undefined. |
| H3 dominance association | `data/h3/dominance_share_mann_whitney.csv`, `results/h3/dominance_share_mann_whitney_report.md` | Whole-lifecycle association; not a prospective causal exposure. |
| H4 annualized and early collaboration sensitivity | `results/h4/annualized_lifetime/`, `data/h4/early/`, `results/h4/early/` | Annualized lifetime values are rate-like counts and still correlate with lifespan; early monthly data are exposure counts, not exact unique-company counts. |
| Sampling funnel | `data/sampling/selection_funnel.csv`, `data/sampling/README.md`, `main_repo_candidates_audit.csv`, branch lists, replacement audit | Initial 250,604 is author-reported; 1,089 is the selection audit, while 980 and 108 are parallel branches. |
| Six/12/24-month and maintenance sensitivity | `results/outcome_sensitivity/` | Threshold/maintenance tables are author-reported aggregates where marked; row-level event histories are not redistributed. |
| H1 annotation agreement and review reasons | `annotation/data/h1_category_agreement_*`, `h1_category_review_suggested_changes.csv`, `annotation/README.md` | 938/1,003 comparable pairs = 93.52%, κ=.9227; 938/1,012 = 92.69% full-cohort coverage with a recorded agreement. |
| Motivation annotation | `annotation/data/motivation_random100_paired_labels.csv`, `h3_random100_manual_cohens_kappa.csv`, `motivation_batch_audits/` | 95/100 and 92/100; no third annotator or blinded duplicate procedure is claimed. |
| SHAP feature ordering | `results/rq3_shap/` | Full-history 1,012-project explanatory model (334/678), separate from temporal RQ3; SHAP values have no hypothesis-test p-values. |
| Cox output | `results/statistical_inference/cox/` | Archived original full-history inference; not used to replace the revised prospective RQ3 classifier. |


## Prediction scope

The rerun uses the same 1,012 projects in each window. Monthly behavioral features and retention follow-up stay within the first 12, 24 or 36 calendar months after project creation. Motivation is treated as project-level fixed coding; the historical availability of other static metadata has not independently been established. This is fixed-endpoint classification of the full cohort, not a risk-set survival analysis conditional on being alive at the landmark.

The corrected endpoint contains 402 active and 610 inactive labels, including retrospective multisignal/successor evidence, some from 2026. It is distinct from the 334/678 primary commit-only endpoint and the author-reported 397/615 any-2025-activity sensitivity. See `results/outcome_sensitivity/README.md`.

Company-grouped outer folds keep companies disjoint; the same five assignments are used across windows. Leave-one-company-out holds out each of 12 companies. The chosen models are descriptive winners of grouped OOF evaluation; no independent final test set or repeated random group-assignment analysis is claimed. Confidence intervals resample company clusters in the saved predictions (2,000 replicates); they do not retrain models or capture model-selection uncertainty. Small and single-class companies constrain interpretation; AUC/AP are omitted by the reporting convention for single-class companies, while Brier is retained.

## Annotation and sampling scope

H1 and motivation annotation result tables are omitted from this package version. Prompt specifications and model-call scripts remain in `annotation/` and `scripts/`; the current package does not claim to release annotation agreement or disagreement-resolution records.

The sampling audits reproduce 1,769 candidates -> 1,089 groups -> 980 high-confidence selections plus 23 reviewed retains/replacements -> 1,003 -> nine additions -> 1,012. The 108 manual cases form a parallel review branch; 1,089 is not a rounded 980+108. See `data/sampling/README.md` for the one additional filtered group, historical metadata limitations and repository-name mappings.


