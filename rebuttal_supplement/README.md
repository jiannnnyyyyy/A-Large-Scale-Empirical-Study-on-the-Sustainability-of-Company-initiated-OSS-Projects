# Rebuttal supplement: evidence for the response letter

This package contains **only the files that support numbers actually cited in the response
letter**. Everything else that was in the earlier package version (legacy Cox/H5 snapshots, the
whole-lifecycle and 36-month-landmark H4 analyses, the full 54-row model-comparison table, the
SHAP outputs already reported as Fig. 3 in the paper, and the sampling branch files not used in
the letter) has been removed.

## Reviewer A

| Q | Claim in the letter | Evidence files |
|---|---|---|
| A1 | Original full-history design could overlap; 678 of 1,012 projects had no 2025 activity | `results/outcome_sensitivity/activity_threshold_sensitivity.csv` (12-month row: 334 active / 678 inactive) |
| A1 | RQ3 rebuilt on the first 12/24/36 months after project creation; features strictly precede the outcome window | `data/rq3_temporal_landmark/feature_columns.json`, `data/rq3_temporal_landmark/features.csv`, `data/rq3_temporal_landmark/window_audit.csv` (creation, landmark and follow-up month per project/window), `scripts/rq3/rq3_early_landmark_feature_builder_snapshot.py` |
| A1 | Active projects = any commit/PR/issue/release activity in 2025 -> 402 active, 610 inactive | `results/rq3_temporal_landmark/cohort_counts.csv`, `data/rq3_temporal_landmark/cohort_counts.csv` |
| A1 | Stratified five-fold ROC-AUC 0.72 / 0.77 / 0.82 at 12/24/36 months | `results/rq3_temporal_landmark/best_models.csv` (`protocol=stratified`: 0.7174 / 0.7736 / 0.8149), `results/rq3_temporal_landmark/oof_predictions.csv` |
| A1 | Company-grouped validation ROC-AUC 0.68 / 0.75 / 0.78 | `results/rq3_temporal_landmark/best_models.csv` (`protocol=company_grouped`: 0.6785 / 0.7453 / 0.7776), `results/rq3_temporal_landmark/oof_predictions.csv`, `scripts/rq3/rq3_project_level_modeling_snapshot.py` |
| A2 | H3: Cox replaced by Mann-Whitney on dominance share, p = 3.11e-57, effect size 0.62 | `data/h3/dominance_share_mann_whitney.csv`, `data/h3/dominance_share_analysis_sample.csv`, `data/h3/dominance_share_group_descriptives.csv` |
| A2 | H4: annualized collaboration breadth instead of cumulative (active median 0.72 vs inactive 0.21, p = 2.53e-32) | `results/h4/annualized_lifetime/h4_lifetime_annualized_mann_whitney.csv` (`lifetime_enterprise_only_per_year`), `data/h4/annualized_lifetime/h4_lifetime_annualized_features.csv`, `results/h4/annualized_lifetime/h4_lifetime_annualized_spearman_label.csv`, `scripts/h4/analyze_h4_lifetime_annualized.py` |
| A2 | H5 uses ratios that do not grow mechanically with project age | `results/h4/annualized_lifetime/h4_lifetime_annualized_spearman_lifespan.csv` (cumulative vs annualized correlation with lifespan), `scripts/h4/analyze_h4_company_collaboration.py` |
| A3 | Sampling frame: 250,604 repositories -> 1,769 candidates -> 1,003 retained -> 1,012 projects | `data/sampling/selection_funnel.csv`, `data/sampling/main_repo_candidates_audit.csv` |
| A3 | After inclusion criteria and manual review: 1,003 retained, plus nine foundation/community projects | `data/sampling/main_repo_selected_for_analysis.csv`, `data/sampling/main_repo_manual_review.csv`, `data/sampling/repository_replacement_audit.csv`, `data/sampling/final_main_repo.csv`, `data/sampling/foundation_community_additions.csv`, `scripts/sampling/select_main_repos.py`, `scripts/sampling/build_final_main_repo_table.py` |
| A3 | Star/license/language screening used metadata at collection time; deleted/private projects not recoverable | See "Scope and limits" below |
| A4 | 13 projects have active successors; relabeling raises the active rate from 33.0% to 34.3% | `results/outcome_sensitivity/successor_project_comparison.csv` (13 rows), `results/outcome_sensitivity/transfer_successor_sensitivity.csv` (0.3300 -> 0.3429), `data/rq3_temporal_landmark/successor_label_audit.csv` |
| A4 | 6- and 24-month thresholds give 279 and 398 active projects | `results/outcome_sensitivity/activity_threshold_sensitivity.csv` |
| A5 | Grouped fold composition identical across the three windows; pooled AUC 0.68 / 0.75 / 0.78; LOO pooled 0.68 / 0.73 / 0.78 | `results/rq3_temporal_landmark/fold_composition.csv`, `results/rq3_temporal_landmark/best_models.csv`, `results/rq3_temporal_landmark/leave_one_company_out_predictions.csv`, `results/rq3_temporal_landmark/leave_one_company_out_fold_metrics.csv`, `results/rq3_temporal_landmark/company_level_performance.csv`, `results/rq3_temporal_landmark/uncertainty_intervals.csv`, `scripts/rq3/run_company_robustness.py` |

## Reviewer B

| Q | Claim in the letter | Evidence files |
|---|---|---|
| B1 | Only 63 (6%) inactive projects have issue/PR/release activity; only 9 exceed 10 issue/PRs in 2025, so labels are stable under maintenance metrics | `results/outcome_sensitivity/inactive_maintenance_audit_summary.csv` (63 / 1,012 = 6.2%; 9 reclassified), `results/outcome_sensitivity/maintenance_signal_sensitivity.csv` |
| B2 | Novelty: same factor can differ between company-initiated and community projects | No new file; the letter cites the comparison against prior work [ref.16] and the H3 dominance result above |
| B3 | Annotation: GPT-4o-mini, temperature 0, prompts and company-domain mapping released; H1 92.7% agreement (kappa 0.92); motivation 95% category / 92% subcategory agreement (kappa 0.93 / 0.90) | `annotation/prompts/h1_domain_classification.md`, `annotation/prompts/h2_motivation_classification.md`, `annotation/prompts/rq3_project_level_llm_fewshot.md`, `scripts/rq3/test_rq3_project_level_llm.py` |
| B4 | Prediction performance stable across companies | `results/rq3_temporal_landmark/company_level_performance.csv`, `results/rq3_temporal_landmark/fold_composition.csv`, `results/rq3_temporal_landmark/uncertainty_intervals.csv` |

## Reviewer C

| Q | Claim in the letter | Evidence files |
|---|---|---|
| C1 | Binary status at a fixed cutoff with no observed inactivity date -> cross-validated classification instead of Cox | `results/rq3_temporal_landmark/manifest.json` (endpoint, cohort and evaluation settings), `results/rq3_temporal_landmark/validation.json`, `data/rq3_temporal_landmark/cohort_counts.csv` |
| C2 | SHAP on HistGB: reviewed-PR ratio strongest, then dominance share, then collaborating-company count (Fig. 3 of the paper) | Reported in the manuscript; no SHAP file is duplicated in this supplement |

## How the sampling counts break down

`selection_funnel.csv` is the machine-readable summary of the compact funnel
**250,604 -> 1,769 -> 1,003 -> 1,012**:

1. `main_repo_candidates_audit.csv`: 1,769 candidate records in 1,089 project groups
   (1,021 groups with a single candidate, 68 with several).
2. `main_repo_selected_for_analysis.csv`: 980 retained high-confidence representatives;
   `main_repo_manual_review.csv`: 108 groups for review. These are **parallel branches**, so
   980 + 108 = 1,088 is not a sequential stage and is not a rounded 1,089. One further
   automatic-flagged group, `azure/azure-batch-apps-blender` (`repo_role=unknown`), fails the
   analysis filter and sits outside both branches.
3. `repository_replacement_audit.csv`: 12 replacement repositories and 11 manually retained
   projects, adding 23 records to the 980, giving the 1,003 rows of `final_main_repo.csv`
   (of the 108 review groups, 23 appear in the final set and 85 do not).
4. `foundation_community_additions.csv`: nine explicitly recorded additions
   (`category_source=manual_foundation_review`), giving 1,012 analysis projects.

## Scope and limits

- Every number cited in the letter can be read directly from the tables listed above; this package
  deliberately ships no verification script, no derived reports of its own and no duplicate of
  figures already in the manuscript.
- The prediction run is a fixed-endpoint classification of the full 1,012-project cohort, not a
  risk-set survival analysis. It uses the corrected 402/610 endpoint, which includes retrospective
  multi-signal and successor evidence; it is distinct from the primary commit-only 334/678
  endpoint used for the H3/H4 group comparisons. Company-grouped five-fold selects the reported
  models (extratrees at 12 months, deep_attentive_mlp at 24, random forest at 36); the
  leave-one-company-out run reuses those models. The bootstrap intervals resample companies with
  replacement (2,000 replicates), and per-company AUC is reported as NA for companies that contain
  only one outcome class.
- Threshold, maintenance and successor-sensitivity rows are author-reported aggregates. The
  package does not include raw event histories, so their arithmetic is internally consistent but
  cannot be re-derived here.
- H1 and motivation annotation result tables are **not** in this package; the letter's agreement
  figures come from the authors' own records. Prompt specifications and the scoring script are
  included as above. The company-domain mapping is part of the anonymized repository, not of this
  supplement.
- The initial search frame of 250,604 repositories is author-reported and the complete search
  export is not included. Star, license and language screening used metadata available at
  collection time, and the retained records contain 2026 update/commit timestamps; these snapshots
  cannot by themselves verify a historical 31 December 2025 screen or a uniform ten-year
  repository-age rule. Projects deleted or made private before collection are not recoverable, so
  the 33.0% active rate describes the observable-project frame rather than a population estimate.
