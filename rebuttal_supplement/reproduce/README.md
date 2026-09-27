# Reproduction helpers

Install the lightweight checking dependencies from `requirements.txt`, then run from any directory:

```bash
python /path/to/rebuttal_supplement/reproduce/verify_package.py
python /path/to/rebuttal_supplement/reproduce/recompute_company_uncertainty.py --check
```

The first command verifies complete file checksum coverage and independently recomputes the saved 54 pooled-model metric rows, 270 fold rows, 72 per-company rows, 36 uncertainty point estimates, H3/H4 tests and SHAP mean-absolute attributions. It also checks label joins, fold/company composition, monthly window limits and selection branches. H1 and motivation annotation records are omitted and are not checked.

The second command replays all 36 percentile intervals with the original source/window order, seed 42 and 2,000 company-cluster replicates. It uses saved grouped-OOF/LOO probabilities, without retraining. `--output NEW_PATH.csv` optionally saves recomputed intervals and refuses to overwrite an existing file.

Threshold/maintenance sensitivity tables marked author-reported are checked for arithmetic only. Checks cannot certify raw event completeness, original collection dates, historical static-feature availability, repository identity, or missing annotation logs.

The source training snapshots under `scripts/` may require the original layout, raw data and external credentials. No API is called by these two checking commands. Cox/H5 legacy output files are retained for provenance, not silently treated as revised analyses.
