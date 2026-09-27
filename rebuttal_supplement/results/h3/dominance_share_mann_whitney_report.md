# Dominance-share group-difference analysis

## Research question and estimand

We compare the project-level distribution of `dominance_share` between projects
classified as active and inactive at the 2025 observation cutoff. The analysis
estimates a distributional difference and does not make a causal claim.

`dominance_share` is the proportion of observed project months in which the
initiating company was classified as dominant. The monthly dominance indicators
are aggregated to one project-level value before the group comparison.

## Statistical test

- Main test: two-sided Mann--Whitney U test.
- Effect size: rank-biserial effect, equivalent to Cliff's delta for this two-group comparison.
- Directional sensitivity check: one-sided alternative active > inactive.
- Input: `<PROJECT_ROOT>/analyse1/H2/2/survival_h2/h2_survival_project_sample_model.csv`.

## Results

- Active: n=334, median=0.4737, IQR=[0.1804, 0.8077].
- Inactive: n=678, median=0.0769, IQR=[0.0226, 0.2100].
- Median difference (active - inactive): 0.3967.
- Two-sided Mann--Whitney U: U=182866.0, p=3.114e-57.
- Directional p-value for active > inactive: 1.557e-57.
- Common-language effect: 0.8075.
- Rank-biserial effect: 0.6151.

The active group has a higher dominance-share distribution than the inactive
group in this sample. This result is an observational group difference and does
not establish that company dominance causes project survival.

## Output files

- `h3_dominance_share_mann_whitney.csv`: test statistic and effect size.
- `h3_dominance_share_group_descriptives.csv`: group descriptives.
- `h3_dominance_share_analysis_sample.csv`: analysis sample.
