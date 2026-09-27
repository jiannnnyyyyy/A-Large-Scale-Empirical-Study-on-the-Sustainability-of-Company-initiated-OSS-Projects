#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Build the H2 project-level table from H1/projectsghs/！final_main_repowithcategory.csv.

The output combines:
- project metadata and H1 category/match labels from the final main-repo table
- derived survival dates for H2
- summaries from data/<Company>/<owner-repo>/company_monthly_metrics.csv

Main output:
<PROJECT_ROOT>/analyse1/H2/2/h2_project_table.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd


PROJECT_ROOT = Path("<PROJECT_ROOT>")
DEFAULT_PROJECTS_CSV = PROJECT_ROOT / "analyse1/H1/projectsghs/！final_main_repowithcategory.csv"
DEFAULT_DATA_ROOT = PROJECT_ROOT / "data"
DEFAULT_OUTPUT = PROJECT_ROOT / "analyse1/H2/2/h2_project_table.csv"
INACTIVITY_MONTHS = 12


def repo_slug_from_url(repo_url: str) -> str:
    url = (repo_url or "").strip()
    if url.endswith(".git"):
        url = url[:-4]
    parts = [part for part in url.split("/") if part]
    if len(parts) < 2:
        return "invalid-repo"
    return f"{parts[-2]}-{parts[-1]}"


def parse_period(value: Any) -> pd.Period | None:
    if pd.isna(value):
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        return pd.Period(pd.to_datetime(text), freq="M")
    except Exception:
        return None


def fmt_period(period: pd.Period | None) -> str:
    if period is None:
        return ""
    return period.to_timestamp().strftime("%b-%y")


def months_diff(start: pd.Period | None, end: pd.Period | None) -> float:
    if start is None or end is None or end < start:
        return np.nan
    return float(end.ordinal - start.ordinal)


def status_from_row(row: pd.Series) -> str:
    for col in ("status_for_h1", "project_status", "status_in_2025"):
        if col in row and not pd.isna(row[col]):
            value = str(row[col]).strip()
            if value:
                return "Active" if value.lower() == "active" else "Inactive"
    if "survived_2025" in row and not pd.isna(row["survived_2025"]):
        try:
            return "Active" if int(float(row["survived_2025"])) == 1 else "Inactive"
        except Exception:
            pass
    return ""


def safe_last(series: pd.Series) -> float:
    clean = pd.to_numeric(series, errors="coerce").dropna()
    if clean.empty:
        return np.nan
    return float(clean.iloc[-1])


def months_between(start_ym: str | None, end_ym: str | None) -> float:
    if not start_ym or not end_ym:
        return np.nan
    try:
        start = pd.Period(start_ym, freq="M")
        end = pd.Period(end_ym, freq="M")
        return float(end.ordinal - start.ordinal + 1)
    except Exception:
        return np.nan


def summarize_metrics(metrics_path: Path) -> Dict[str, Any]:
    df = pd.read_csv(metrics_path)
    if df.empty:
        return {"metrics_months": 0}

    df = df.copy()
    if "is_dominant" not in df.columns:
        df["is_dominant"] = 0

    numeric_cols = [
        "company_commit_total",
        "is_dominant",
        "company_commit_ratio",
        "company_developer_ratio",
        "breadth_modules_company",
        "collaboration_company_total",
        "attract_3m_external",
        "retention_3m_external",
        "external_developer_no_bot",
        "main_developers",
        "commit_total",
        "developer_total",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df["year_month"] = df["year_month"].astype(str)
    company_active = df["company_commit_total"].fillna(0) > 0
    dominant = df["is_dominant"].fillna(0) > 0
    active_ym = df.loc[company_active, "year_month"]
    dominant_ym = df.loc[dominant, "year_month"]

    total_months = int(len(df))
    active_months = int(company_active.sum())
    dominant_months = int(dominant.sum())
    commit_total_sum = float(df["commit_total"].sum()) if "commit_total" in df.columns else np.nan
    developer_total_mean = float(df["developer_total"].mean()) if "developer_total" in df.columns else np.nan

    return {
        "metrics_months": total_months,
        "company_active_months": active_months,
        "company_active_share": active_months / total_months if total_months else np.nan,
        "company_dominant_months": dominant_months,
        "company_dominant_share": dominant_months / total_months if total_months else np.nan,
        "company_dominant_active_share": dominant_months / active_months if active_months else np.nan,
        "company_active_first_ym": active_ym.min() if not active_ym.empty else "",
        "company_active_last_ym": active_ym.max() if not active_ym.empty else "",
        "company_dominant_first_ym": dominant_ym.min() if not dominant_ym.empty else "",
        "company_dominant_last_ym": dominant_ym.max() if not dominant_ym.empty else "",
        "company_active_span_months": months_between(active_ym.min() if not active_ym.empty else None, active_ym.max() if not active_ym.empty else None),
        "company_dominant_span_months": months_between(dominant_ym.min() if not dominant_ym.empty else None, dominant_ym.max() if not dominant_ym.empty else None),
        "company_commit_ratio_mean": float(df["company_commit_ratio"].mean()) if "company_commit_ratio" in df.columns else np.nan,
        "company_commit_ratio_median": float(df["company_commit_ratio"].median()) if "company_commit_ratio" in df.columns else np.nan,
        "company_commit_ratio_max": float(df["company_commit_ratio"].max()) if "company_commit_ratio" in df.columns else np.nan,
        "company_commit_ratio_last": safe_last(df["company_commit_ratio"]) if "company_commit_ratio" in df.columns else np.nan,
        "company_developer_ratio_mean": float(df["company_developer_ratio"].mean()) if "company_developer_ratio" in df.columns else np.nan,
        "breadth_modules_company_mean": float(df["breadth_modules_company"].mean()) if "breadth_modules_company" in df.columns else np.nan,
        "collaboration_company_total_mean": float(df["collaboration_company_total"].mean()) if "collaboration_company_total" in df.columns else np.nan,
        "attract_3m_external_mean": float(df["attract_3m_external"].mean()) if "attract_3m_external" in df.columns else np.nan,
        "retention_3m_external_mean": float(df["retention_3m_external"].mean()) if "retention_3m_external" in df.columns else np.nan,
        "external_developer_no_bot_mean": float(df["external_developer_no_bot"].mean()) if "external_developer_no_bot" in df.columns else np.nan,
        "main_developers_mean": float(df["main_developers"].mean()) if "main_developers" in df.columns else np.nan,
        "commit_total_mean": float(df["commit_total"].mean()) if "commit_total" in df.columns else np.nan,
        "commit_total_sum": commit_total_sum,
        "commit_total_last": safe_last(df["commit_total"]) if "commit_total" in df.columns else np.nan,
        "commit_total_last3m_mean": float(df["commit_total"].tail(3).mean()) if "commit_total" in df.columns else np.nan,
        "developer_total_mean": developer_total_mean,
    }


def numeric_from(row: pd.Series, col: str) -> float:
    if col not in row or pd.isna(row[col]):
        return np.nan
    return float(pd.to_numeric(row[col], errors="coerce"))


def build_project_row(row: pd.Series, data_root: Path) -> dict[str, Any]:
    repo_url = str(row.get("repo_url", "")).strip()
    repo_slug = repo_slug_from_url(repo_url)
    company_name = str(row.get("company_name", "")).strip()
    owner = str(row.get("owner", "")).strip()
    repo = str(row.get("repo", "")).strip()
    repo_full_name = str(row.get("name", "")).strip() or f"{owner}/{repo}".strip("/")

    creation = parse_period(row.get("createdAt"))
    last_commit = parse_period(row.get("lastCommit"))
    if last_commit is None:
        last_commit = parse_period(row.get("pushedAt"))
    if last_commit is None:
        last_commit = parse_period(row.get("updatedAt"))
    death = last_commit + INACTIVITY_MONTHS if last_commit is not None else None

    status = status_from_row(row)
    metrics_path = data_root / company_name / repo_slug / "company_monthly_metrics.csv"

    out: dict[str, Any] = {
        "org_name": owner.lower() if owner else "",
        "company_name": company_name,
        "repo_full_name": repo_full_name,
        "repo_url": repo_url,
        "creation_ym": fmt_period(creation),
        "last_commit_ym": fmt_period(last_commit),
        "death_ym": fmt_period(death),
        "lifespan_months": months_diff(creation, death),
        "creation_year": int(creation.year) if creation is not None else np.nan,
        "last_commit_year": int(last_commit.year) if last_commit is not None else np.nan,
        "category": row.get("category", ""),
        "category_label": row.get("category_label", ""),
        "is_match": pd.to_numeric(row.get("is_match", np.nan), errors="coerce"),
        "original_is_match": pd.to_numeric(row.get("original_is_match", np.nan), errors="coerce"),
        "status_in_2025": status,
        "repo_slug": repo_slug,
        "metrics_path": str(metrics_path),
        "metrics_found": int(metrics_path.exists()),
        "stargazers": numeric_from(row, "stargazers"),
        "forks": numeric_from(row, "forks"),
        "contributors": numeric_from(row, "contributors"),
        "commits": numeric_from(row, "commits"),
        "totalIssues": numeric_from(row, "totalIssues"),
        "totalPullRequests": numeric_from(row, "totalPullRequests"),
        "mainLanguage": row.get("mainLanguage", ""),
        "isArchived": row.get("isArchived", ""),
        "isFork": row.get("isFork", ""),
    }
    for col in ("stargazers", "forks", "contributors", "commits", "totalIssues", "totalPullRequests"):
        out[f"log_{col}"] = np.log1p(out[col]) if pd.notna(out[col]) and out[col] >= 0 else np.nan

    if metrics_path.exists():
        try:
            out.update(summarize_metrics(metrics_path))
        except Exception as exc:
            out["metrics_read_error"] = f"{type(exc).__name__}: {exc}"
    return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build H2 project table from final main repo table.")
    parser.add_argument("--projects-csv", type=Path, default=DEFAULT_PROJECTS_CSV)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--company", help="Only include one company.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    projects = pd.read_csv(args.projects_csv).copy()
    if args.company:
        projects = projects[projects["company_name"].astype(str).str.lower() == args.company.strip().lower()].copy()

    rows = [build_project_row(row, args.data_root) for _, row in projects.iterrows()]
    out = pd.DataFrame(rows)
    out["survived_2025"] = (out["status_in_2025"].astype(str).str.lower() == "active").astype(int)
    out["event_observed"] = 1 - out["survived_2025"]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False)

    print(f"Rows written : {len(out)}")
    print(f"Metrics found: {int(out['metrics_found'].sum()) if 'metrics_found' in out else 0}")
    print(f"Active       : {int(out['survived_2025'].sum())}")
    print(f"Inactive     : {int((1 - out['survived_2025']).sum())}")
    print(f"Output       : {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
