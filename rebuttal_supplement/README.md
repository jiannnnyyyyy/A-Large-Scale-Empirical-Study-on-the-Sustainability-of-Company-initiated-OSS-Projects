# Rebuttal supplement

Evidence for the response letter, question by question. Each entry gives the point made in the
letter and the files that support it.

## Reviewer A

**A1 Temporal validity.** RQ3 was rebuilt so the feature-observation window strictly precedes the
prediction window: features come only from the first 12, 24 or 36 months after project creation,
and the landmark falls before 2025 for every project. Broadening "active" to any commit, pull
request, issue or release activity in 2025 gives 402 active and 610 inactive projects. Prediction
remains acceptable at every landmark under both stratified five-fold (ROC-AUC 0.72 / 0.77 / 0.82)
and company-grouped validation (0.68 / 0.75 / 0.78), so the temporal correction does not remove
the predictive signal.
`data/rq3_temporal_landmark/features.csv`, `data/rq3_temporal_landmark/window_audit.csv`,
`data/rq3_temporal_landmark/feature_columns.json`, `results/rq3_temporal_landmark/cohort_counts.csv`,
`results/rq3_temporal_landmark/best_models.csv`, `results/rq3_temporal_landmark/oof_predictions.csv`,
`scripts/rq3/rq3_early_landmark_feature_builder_snapshot.py`,
`scripts/rq3/rq3_project_level_modeling_snapshot.py`

**A2 Temporal alignment of H3-H5.** RQ2 identifies factors associated with sustainability rather
than causal or time-to-event effects, so the lifecycle measure behind H3 is tested with a
Mann-Whitney comparison instead of Cox: the active group has a higher dominance share
(p = 3.11e-57, rank-biserial effect 0.62). For H4 the cumulative collaboration count is replaced
by an annualized breadth measure that does not grow with exposure duration, and the group
difference persists (active median 0.72 vs inactive 0.21, p = 2.53e-32). H5 is built from ratios
that do not mechanically increase with project age.
`data/h3/dominance_share_mann_whitney.csv`, `data/h3/dominance_share_analysis_sample.csv`,
`data/h3/dominance_share_group_descriptives.csv`,
`results/h4/annualized_lifetime/h4_lifetime_annualized_mann_whitney.csv`,
`results/h4/annualized_lifetime/h4_lifetime_annualized_spearman_lifespan.csv`,
`data/h4/annualized_lifetime/h4_lifetime_annualized_features.csv`,
`scripts/h4/analyze_h4_lifetime_annualized.py`

**A3 Sampling frame.** The cohort follows widely used GitHub-based sampling practice: 1,769
company-attributed candidates were screened against the inclusion criteria and manually reviewed,
1,003 projects were retained, and nine foundation/community projects were added, giving 1,012
projects over roughly ten years. The visible audit trail is 1,769 candidates in 1,089 project
groups, 980 high-confidence selections, 108 groups sent to parallel manual review, and 23
retained/replaced repositories. Because projects deleted or made private before collection cannot
be recovered, the 33.0% rate is a within-observable-frame figure, not a population estimate.
`data/sampling/selection_funnel.csv`, `data/sampling/main_repo_candidates_audit.csv`,
`data/sampling/main_repo_selected_for_analysis.csv`, `data/sampling/main_repo_manual_review.csv`,
`data/sampling/repository_replacement_audit.csv`, `data/sampling/final_main_repo.csv`,
`data/sampling/foundation_community_additions.csv`, `scripts/sampling/select_main_repos.py`

**A4 Active/inactive labels.** A manual check found only 13 inactive projects with an active
successor; relabeling them moves the active rate from 33.0% to 34.3%. The 12-month no-commit
definition is kept as a widely used convention because a 6-month threshold risks misclassifying
infrequently updated projects while 24 months delays inactivity detection; the sensitivity run
yields 279 and 398 active projects at those thresholds.
`results/outcome_sensitivity/successor_project_comparison.csv`,
`results/outcome_sensitivity/transfer_successor_sensitivity.csv`,
`results/outcome_sensitivity/activity_threshold_sensitivity.csv`,
`data/rq3_temporal_landmark/successor_label_audit.csv`

**A5 Grouped recomputation.** In the recomputed RQ3 the grouped five-fold composition is identical
across the three landmarks (fold 1 Google; fold 2 Intel and Zend; fold 3 Microsoft; fold 4
Canonical and JetBrains; fold 5 Apple, Oracle, Pivotal, RedHat, Tencent and VMware), with pooled
AUCs 0.68 / 0.75 / 0.78; leave-one-company-out gives 0.68 / 0.73 / 0.78.
`results/rq3_temporal_landmark/fold_composition.csv`,
`results/rq3_temporal_landmark/leave_one_company_out_predictions.csv`,
`results/rq3_temporal_landmark/leave_one_company_out_fold_metrics.csv`,
`results/rq3_temporal_landmark/company_level_performance.csv`,
`results/rq3_temporal_landmark/uncertainty_intervals.csv`,
`scripts/rq3/run_company_robustness.py`

## Reviewer B

**B1 Sensitivity to maintenance beyond commits.** Of the inactive projects only 63 (6%) show any
issue, PR or release activity, and only nine have more than ten issues or PRs in 2025, so the
labels are nearly stable when non-commit maintenance signals are taken into account.
`results/outcome_sensitivity/inactive_maintenance_audit_summary.csv`,
`results/outcome_sensitivity/maintenance_signal_sensitivity.csv`

**B2 Novelty.** Prior OSS work has examined many of these factors; the contribution is the first
systematic large-scale study in the company-initiated setting, where the same factor can carry a
different association - prior work on community-driven projects links company domination to poorer
sustainability, whereas here longer initiating-company dominance is positively associated with
sustainability. This is an argument in the letter, supported by the H3 result under A2.

**B3 Annotation and reproducibility.** The anonymized repository carries the prompts, model-call
settings and the complete company-domain mapping. Classification used GPT-4o-mini at temperature 0
with model-assisted coding followed by independent checking; H1 agreement was 938 of 1,012 projects
(92.7%, Cohen's kappa 0.92) and a 100-project motivation sample reached 95% category agreement
(kappa 0.93) and 92% subcategory agreement (kappa 0.90). Agreement tables themselves are the
authors' records and are not distributed here.
`annotation/prompts/h1_domain_classification.md`,
`annotation/prompts/h2_motivation_classification.md`,
`annotation/prompts/rq3_project_level_llm_fewshot.md`,
`scripts/rq3/test_rq3_project_level_llm.py`

**B4 Company-level robustness.** Same evidence as A5: performance is stable across companies.

## Reviewer C

**C1 Why classification instead of Cox.** RQ2 asks which factors are associated with
sustainability while RQ3 asks whether those factors predict active versus inactive status by the
end of 2025; the outcome is a binary status at a fixed cutoff with no observed time of inactivity,
so cross-validated classification is the appropriate design rather than survival analysis.
`results/rq3_temporal_landmark/manifest.json`, `results/rq3_temporal_landmark/validation.json`

**C2 Feature importance.** SHAP on HistGB, the best-performing model, ranks the reviewed-PR ratio
first, followed by dominance share and collaborating-company count; this is reported as Fig. 3 in
the paper and is not duplicated in this package.

## Scope

- The prediction run is a fixed-endpoint classification of the 1,012-project cohort on the
  corrected 402/610 endpoint, which includes retrospective multi-signal and successor evidence; it
  is distinct from the commit-only 334/678 endpoint behind the H3/H4 group comparisons.
- Threshold, maintenance and successor-sensitivity tables are author-reported aggregates; the
  package holds no raw event histories, so their arithmetic is internally consistent but cannot be
  re-derived here.
- Star, license and language screening used metadata available at collection time.
