# Supplemental Material

This package contains the data tables, scripts, results, and prompts needed to inspect the analyses reported in the `A Large-Scale Empirical Study on the Sustainability of Company-initiated OSS Projects`.

# Rebuttal addendum

The temporally valid RQ3 rerun, company-level robustness results, uncertainty intervals, and H4 sensitivity analyses are organized in [`rebuttal_supplement/`](rebuttal_supplement/).

See the [reviewer-question evidence index](rebuttal_supplement/CLAIM_EVIDENCE_INDEX.md) for exact file locations, definitions, and remaining source limitations.


## Structure

```text
supplemental_material/
├── data/
│   ├── final_project_table.csv
├── prompts/
└── scripts/
    ├── h1/
    ├── h2/
    ├── h3/
    ├── h4/
    ├── h5/
    ├── rq1/
    └── rq3/
```

## Data

`data/final_project_table.csv` is the final project sample. 

## Prompts

`prompts/` contains saved LLM prompts.

## Scripts

Scripts are included for inspection and rerunning selected analyses.

`scripts/rq1/github_company_commit_ranking_2015_2024.sql` contains the BigQuery SQL used as the exploratory GitHub company commit-ranking query for 2015-2024. The original query depended on the historical GitHub commits public table in BigQuery; that public table may no longer be available or accessible in the same form. To rerun it, replace the table name with an accessible local mirror or export that provides compatible `committer.email` and `committer.time_sec` fields.

External API scripts read credentials from environment variables such as `GITHUB_TOKEN`.
