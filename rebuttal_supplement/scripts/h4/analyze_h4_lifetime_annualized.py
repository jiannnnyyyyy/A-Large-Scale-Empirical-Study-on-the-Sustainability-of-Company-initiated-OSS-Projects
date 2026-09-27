#!/usr/bin/env python3
"""Annualize the existing whole-lifecycle H4 collaboration count.

The H4 table contains a de-duplicated lifetime count of external collaboration
organizations and lifespan in months. The annualized value is a rate-like
normalization, not a true per-calendar-year identity count: an organization
that appears in multiple years is still counted once in the numerator.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr

ROOT = Path("<PROJECT_ROOT>")
H4 = ROOT / "analyse1/H4/h4_project_level_sample.csv"
LABEL_AUDIT = ROOT / "analyse1/RQ3/early_landmark_results/revised_labels_motivation/label_mapping_audit.csv"
OUT = ROOT / "analyse1/RQ3/early_landmark_results/revised_labels_motivation/h4_lifetime_annualized"


def company_count_without_volunteer(row: pd.Series) -> float:
    total = pd.to_numeric(row.get("collaboration_company_total"), errors="coerce")
    if pd.isna(total):
        return np.nan
    names = str(row.get("collaboration_companies", ""))
    has_volunteer = any(x.strip().casefold() == "volunteer" for x in names.split(";") if x.strip())
    return max(float(total) - float(has_volunteer), 0.0)


def build_frame() -> pd.DataFrame:
    h4 = pd.read_csv(H4)
    labels = pd.read_csv(LABEL_AUDIT)[["repo_full_name", "label_corrected"]]
    frame = h4.merge(labels, on="repo_full_name", how="inner", validate="one_to_one")
    frame["lifespan_months"] = pd.to_numeric(frame["lifespan_months"], errors="coerce")
    frame["collaboration_company_total"] = pd.to_numeric(frame["collaboration_company_total"], errors="coerce")
    frame = frame[frame.lifespan_months.gt(0) & frame.collaboration_company_total.notna()].copy()
    years_exact = frame["lifespan_months"] / 12.0
    years_ceil = np.ceil(years_exact).clip(lower=1)
    frame["lifetime_collaborating_companies_per_year"] = frame["collaboration_company_total"] / years_exact
    frame["lifetime_collaborating_companies_per_calendar_year"] = frame["collaboration_company_total"] / years_ceil
    frame["lifetime_enterprise_only_total"] = frame.apply(company_count_without_volunteer, axis=1)
    frame["lifetime_enterprise_only_per_year"] = frame["lifetime_enterprise_only_total"] / years_exact
    frame["lifetime_enterprise_only_per_calendar_year"] = frame["lifetime_enterprise_only_total"] / years_ceil
    frame["log_lifetime_collaborating_companies_per_year"] = np.log1p(frame["lifetime_collaborating_companies_per_year"])
    frame["log_lifetime_enterprise_only_per_year"] = np.log1p(frame["lifetime_enterprise_only_per_year"])
    frame["years_exact"] = years_exact
    frame["years_ceil"] = years_ceil
    return frame


def run_tests(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    variables = [
        "collaboration_company_total",
        "lifetime_collaborating_companies_per_year",
        "lifetime_collaborating_companies_per_calendar_year",
        "lifetime_enterprise_only_total",
        "lifetime_enterprise_only_per_year",
        "lifetime_enterprise_only_per_calendar_year",
        "log_lifetime_collaborating_companies_per_year",
        "log_lifetime_enterprise_only_per_year",
    ]
    correlations, groups, duration = [], [], []
    y = frame.label_corrected.astype(int)
    for variable in variables:
        x = frame[variable].astype(float)
        rho_y, p_y = spearmanr(x, y)
        rho_d, p_d = spearmanr(x, frame.lifespan_months)
        active, inactive = x[y.eq(1)], x[y.eq(0)]
        u, p_u = mannwhitneyu(active, inactive, alternative="two-sided")
        correlations.append({"variable": variable, "outcome": "label_corrected", "rho": rho_y, "p_value": p_y, "n": len(x)})
        duration.append({"variable": variable, "outcome": "lifespan_months", "rho": rho_d, "p_value": p_d, "n": len(x)})
        groups.append({"variable": variable, "u": u, "p_value": p_u,
                       "n_active": len(active), "n_inactive": len(inactive),
                       "active_median": active.median(), "inactive_median": inactive.median(),
                       "active_mean": active.mean(), "inactive_mean": inactive.mean()})
    return pd.DataFrame(correlations), pd.DataFrame(groups), pd.DataFrame(duration)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    frame = build_frame()
    corr, groups, duration = run_tests(frame)
    frame.to_csv(OUT / "h4_lifetime_annualized_features.csv", index=False)
    corr.to_csv(OUT / "h4_lifetime_annualized_spearman_label.csv", index=False)
    groups.to_csv(OUT / "h4_lifetime_annualized_mann_whitney.csv", index=False)
    duration.to_csv(OUT / "h4_lifetime_annualized_spearman_lifespan.csv", index=False)
    print("shape", frame.shape, "active", int(frame.label_corrected.sum()), "inactive", int((1-frame.label_corrected).sum()))
    print("label correlations")
    print(corr.sort_values("p_value").to_string(index=False))
    print("lifespan correlations")
    print(duration.sort_values("p_value").to_string(index=False))
    print("group tests")
    print(groups.sort_values("p_value").to_string(index=False))


if __name__ == "__main__":
    main()
