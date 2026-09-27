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
