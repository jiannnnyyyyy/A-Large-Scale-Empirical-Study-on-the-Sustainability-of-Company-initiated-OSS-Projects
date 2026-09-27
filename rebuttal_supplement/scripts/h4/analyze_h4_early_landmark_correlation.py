#!/usr/bin/env python3
"""Assess early H4 collaboration exposure without treating lifetime totals as predictors.

The monthly source contains counts, not identities. Therefore ``sum`` variables
are repeated-participation exposure measures, not unique-company counts.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr

from rq3_early_landmark_feature_builder import parse_period, safe_series

ROOT = Path("<PROJECT_ROOT>")
PROJECTS = ROOT / "analyse1/H2/2/survival_h2/h2_survival_project_sample_model.csv"
LABEL_MAPPING = ROOT / "analyse1/RQ3/early_landmark_results/revised_labels_motivation/label_mapping_audit.csv"
OUT = ROOT / "analyse1/RQ3/early_landmark_results/revised_labels_motivation/h4_early"


def aggregate(projects: pd.DataFrame, labels: pd.DataFrame, window: int = 36) -> tuple[pd.DataFrame, pd.DataFrame]:
    target = labels.set_index("repo_full_name")["label_corrected"].astype(int)
    rows, audit = [], []
    for _, project in projects.iterrows():
        repo = project.repo_full_name
        creation = parse_period(project.creation_ym)
        path = Path(str(project.metrics_path))
        if creation is None or not path.exists():
            audit.append(dict(repo_full_name=repo, status="excluded", reason="invalid_creation_or_missing_file"))
            continue
        monthly = pd.read_csv(path)
        monthly["_ym"] = monthly.year_month.map(parse_period)
        monthly = monthly[monthly._ym.notna()].copy()
        index = pd.period_range(creation, periods=window, freq="M")
        if "collaboration_company_total" not in monthly:
            audit.append(dict(repo_full_name=repo, status="excluded", reason="missing_collaboration_count"))
            continue
        by_month = safe_series(monthly.set_index("_ym"), "collaboration_company_total").groupby(level=0).mean()
        series = by_month.reindex(index).fillna(0.0).astype(float)
        available_months = int(by_month.index.intersection(index).nunique())
        annual = [float(series.iloc[i:i + 12].sum()) for i in range(0, window, 12)]
        # These are repeated monthly/annual participation counts, not unique firms.
        row = {
            "repo_full_name": repo,
            "company_name": project.company_name,
            "label_corrected": int(target.loc[repo]),
            "h4_early36_exposure_sum": float(series.sum()),
            "h4_early36_monthly_mean": float(series.mean()),
            "h4_early36_monthly_median": float(series.median()),
            "h4_early36_monthly_std": float(series.std(ddof=0)),
            "h4_early36_active_month_fraction": float(series.gt(0).mean()),
            "h4_early36_annual_exposure_mean": float(np.mean(annual)),
            "h4_early36_annual_exposure_median": float(np.median(annual)),
            "h4_early36_annual_exposure_std": float(np.std(annual)),
            "h4_early36_year1_exposure": annual[0],
            "h4_early36_year2_exposure": annual[1],
            "h4_early36_year3_exposure": annual[2],
        }
        rows.append(row)
        audit.append(dict(repo_full_name=repo, status="included", reason="", creation_ym=str(creation),
                          window_months=window, monthly_rows_in_window=available_months,
                          missing_months_zero_filled=window-available_months,
                          source_definition="monthly collaboration_company_total count; no company identities"))
    return pd.DataFrame(rows), pd.DataFrame(audit)


def tests(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    features = [c for c in frame.columns if c.startswith("h4_early36_")]
    corr_rows, group_rows = [], []
    y = frame.label_corrected.astype(int)
    for col in features:
        x = frame[col].astype(float)
        rho, p = spearmanr(x, y)
        active = x[y.eq(1)]
        inactive = x[y.eq(0)]
        u, p_u = mannwhitneyu(active, inactive, alternative="two-sided")
        corr_rows.append({"test": "spearman", "variable": col, "outcome": "label_corrected",
                          "rho": rho, "p_value": p, "n": len(frame)})
        group_rows.append({"test": "mann_whitney_u", "variable": col, "outcome": "label_corrected",
                           "u": u, "p_value": p_u, "n_active": len(active), "n_inactive": len(inactive),
                           "active_median": active.median(), "inactive_median": inactive.median(),
                           "active_mean": active.mean(), "inactive_mean": inactive.mean()})
    return pd.DataFrame(corr_rows), pd.DataFrame(group_rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--window", type=int, default=36)
    parser.add_argument("--outdir", type=Path, default=OUT)
    args = parser.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    projects = pd.read_csv(PROJECTS)
    labels = pd.read_csv(LABEL_MAPPING)
    features, audit = aggregate(projects, labels, args.window)
    corr, groups = tests(features)
    features.to_csv(args.outdir / "h4_early36_features.csv", index=False)
    audit.to_csv(args.outdir / "h4_early36_audit.csv", index=False)
    corr.to_csv(args.outdir / "h4_early36_spearman.csv", index=False)
    groups.to_csv(args.outdir / "h4_early36_mann_whitney.csv", index=False)
    print("features", features.shape, "included", (audit.status == "included").sum())
    print(corr.sort_values("p_value").to_string(index=False))
    print(groups.sort_values("p_value").to_string(index=False))


if __name__ == "__main__":
    main()
