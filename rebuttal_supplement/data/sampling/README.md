# Sampling and cohort-construction audit

The compact funnel used in the rebuttal is **250,604 -> 1,769 -> 1,003 -> 1,012**. The initial frame count is author-reported; the complete initial search export is not included. The intermediate tables provide this finer breakdown:

1. `main_repo_candidates_audit.csv`: 1,769 candidate records in 1,089 project groups; 1,021 groups have one candidate and 68 have multiple candidates.
2. `main_repo_selection.csv`: one provisional representative per group (1,089 rows). There are 981 automatic flags and 108 manual flags.
3. `main_repo_selected_for_analysis.csv`: 980 retained high-confidence representatives. `main_repo_manual_review.csv`: 108 groups for review. These are parallel branches. One additional automatic-flagged record, `azure/azure-batch-apps-blender`, has `repo_role=unknown` and fails the analysis filter; see `selection_outside_both_branches.csv` and `../../scripts/sampling/select_main_repos.py`.
4. `repository_replacement_audit.csv`: 12 replacement main repositories and 11 manually retained projects, adding 23 records to the 980 high-confidence records, yielding the 1,003 rows of `final_main_repo.csv`. Of the 108 manual-review groups, 23 are represented in this final set and 85 are not.
5. `foundation_community_additions.csv`: nine explicitly recorded additions, yielding 1,012 analysis projects. Source `category_source=manual_foundation_review` identifies them; they are not inferred from unmatched repository names.

`selection_funnel.csv` is the machine-readable branch/count summary. The 1,088 total (980 + 108) is not a separate sequential filtering stage and is not a rounded version of 1,089.

The final metadata artifact is `../sample/final_project_table.csv`. Four names differ from the analysis IDs; the recorded joins are in `../rq3_temporal_landmark/label_mapping_audit.csv`. Homepage links may connect a component, fork or example to another repository, so these joins do not independently validate project identity.

## Collection-time limitation

The supplied rebuttal describes a search frame collected by December 31, 2025 and approximately ten years of observation. The retained CSV metadata includes 2026 update/commit timestamps, and some addition repositories have GitHub creation dates after 2015. These snapshots cannot, by themselves, verify a historical December 31, 2025 star/license/language screen or a uniform ten-year repository-age rule. Original collection logs and project-origin/transfer evidence would be needed for those stronger claims. We retain the existing records without replacing their dates or inventing stage-specific exclusion counts.
