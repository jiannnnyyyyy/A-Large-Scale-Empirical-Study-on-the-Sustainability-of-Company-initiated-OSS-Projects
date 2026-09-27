#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build leakage-controlled RQ3 landmark features.

For each project, this script uses only the first ``window_months`` natural
months after ``creation_ym``.  It deliberately does not read the H5 review
table or any full-lifecycle survival fields.  Missing months inside the
landmark window are represented as zero activity.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


PROJECT_ROOT = Path("<PROJECT_ROOT>")
DEFAULT_PROJECT_TABLE = PROJECT_ROOT / "analyse1/H2/2/survival_h2/h2_survival_project_sample_model.csv"
DEFAULT_OUTPUT = PROJECT_ROOT / "analyse1/RQ3/rq3_early_landmark_features.csv"
DEFAULT_AUDIT = PROJECT_ROOT / "analyse1/RQ3/rq3_early_landmark_audit.csv"
DEFAULT_WINDOWS = (12, 24, 36)

MONTHLY_COLUMNS = [
    "commit_total",
    "developer_total",
    "main_developers",
    "company_commit_total",
    "company_developer",
    "company_commit_ratio",
    "company_developer_ratio",
    "collaboration_company_total",
    "breadth_modules_company",
    "attract_3m_external",
    "retention_3m_external",
    "external_developer_no_bot",
]


def parse_period(value: object) -> pd.Period | None:
    if value is None or pd.isna(value):
        return None
    text = str(value).strip()
    if not text:
        return None
    for fmt in ("%Y-%m", "%b-%y", "%b-%Y"):
        try:
            return pd.Period(pd.to_datetime(text, format=fmt), freq="M")
        except Exception:
            pass
    try:
        return pd.Period(pd.to_datetime(text), freq="M")
    except Exception:
        return None


def numeric(value: object, default: float = 0.0) -> float:
    result = pd.to_numeric(value, errors="coerce")
    return default if pd.isna(result) else float(result)


def safe_series(frame: pd.DataFrame, column: str) -> pd.Series:
    if column not in frame.columns:
        return pd.Series(0.0, index=frame.index)
    return pd.to_numeric(frame[column], errors="coerce").fillna(0.0)


def aggregate_window(monthly: pd.DataFrame, creation: pd.Period, months: int) -> dict[str, float]:
    if "year_month" not in monthly.columns:
        raise ValueError("missing year_month")
    frame = monthly.copy()
    frame["_ym"] = frame["year_month"].map(parse_period)
    frame = frame[frame["_ym"].notna()].copy()
    if frame.empty:
        raise ValueError("no parseable monthly observations")
    # A project should have one row per month; mean aggregation is a safe
    # fallback for the rare duplicate month.
    frame = frame.set_index("_ym")
    index = pd.period_range(creation, periods=int(months), freq="M")
    values = pd.DataFrame(index=index)
    for col in MONTHLY_COLUMNS:
        values[col] = safe_series(frame, col).groupby(level=0).mean()
    values["is_dominant"] = safe_series(frame, "is_dominant").groupby(level=0).max()
    values = values.reindex(index).fillna(0.0)
    values["collaboration_company_share"] = np.divide(
        values["collaboration_company_total"].to_numpy(float),
        values["developer_total"].to_numpy(float),
        out=np.zeros(len(values), dtype=float),
        where=values["developer_total"].to_numpy(float) != 0,
    )
    output: dict[str, float] = {}
    prefix = f"early{int(months)}__"
    for col in MONTHLY_COLUMNS + ["collaboration_company_share"]:
        series = values[col].astype(float)
        # R(t) uses contributor activity in t+1, t+2 and t+3. At a
        # landmark L, only t <= L-3 is observed; never zero-impute the
        # final three not-yet-mature retention observations.
        if col == "retention_3m_external":
            if months <= 3:
                raise ValueError("retention requires a window longer than three months")
            series = series.iloc[:-3]
        output[f"{prefix}{col}_mean"] = float(series.mean())
        output[f"{prefix}{col}_median"] = float(series.median())
        output[f"{prefix}{col}_std"] = float(series.std(ddof=0))
    dominant = values["is_dominant"].gt(0).astype(int)
    output[f"{prefix}dominance_duration"] = float(dominant.sum())
    output[f"{prefix}dominance_share"] = float(dominant.mean())
    return output


def build_features(projects: pd.DataFrame, windows: Iterable[int]) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, object]] = []
    audit: list[dict[str, object]] = []
    for _, project in projects.iterrows():
        repo = str(project.get("repo_full_name", "")).strip()
        creation = parse_period(project.get("creation_ym"))
        observed = numeric(project.get("observed_months"), np.nan)
        path_text = str(project.get("metrics_path", "")).strip()
        metrics_path = Path(path_text)
        for window in windows:
            item = {"repo_full_name": repo, "window_months": int(window), "status": "included", "reason": ""}
            if creation is None:
                item.update(status="excluded", reason="invalid_creation_ym")
                audit.append(item)
                continue
            if not np.isfinite(observed) or observed < int(window):
                item.update(status="excluded", reason="insufficient_observed_months")
                audit.append(item)
                continue
            if not metrics_path.exists():
                item.update(status="excluded", reason="missing_metrics_file")
                audit.append(item)
                continue
            try:
                monthly = pd.read_csv(metrics_path)
                early = aggregate_window(monthly, creation, int(window))
            except Exception as exc:
                item.update(status="excluded", reason=f"metrics_error:{type(exc).__name__}")
                audit.append(item)
                continue
            label = pd.to_numeric(project.get("survived_2025"), errors="coerce")
            if pd.isna(label):
                item.update(status="excluded", reason="missing_label")
                audit.append(item)
                continue
            row: dict[str, object] = {
                "repo_full_name": repo,
                "company_name": str(project.get("company_name", "")),
                "window_months": int(window),
                "landmark_ym": str(creation + int(window) - 1),
                "survived_2025": int(label),
                # These are available at project creation/landmark and are
                # not derived from future lifecycle activity.
                "static__is_match": numeric(project.get("is_match")),
                "static__creation_year": numeric(project.get("creation_year"), float(creation.year)),
                "static__category": str(project.get("category", "")),
                "static__mainLanguage": str(project.get("mainLanguage", "")),
            }
            row.update(early)
            rows.append(row)
            audit.append(item)
    return pd.DataFrame(rows), pd.DataFrame(audit)


def parse_windows(value: str) -> tuple[int, ...]:
    return tuple(int(part.strip()) for part in value.split(",") if part.strip())


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-table", type=Path, default=DEFAULT_PROJECT_TABLE)
    parser.add_argument("--windows", default="12,24,36")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--audit", type=Path, default=DEFAULT_AUDIT)
    args = parser.parse_args()
    projects = pd.read_csv(args.project_table)
    features, audit = build_features(projects, parse_windows(args.windows))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    features.to_csv(args.output, index=False)
    audit.to_csv(args.audit, index=False)
    print(f"wrote {args.output} rows={len(features)} cols={len(features.columns)}")
    print(f"wrote {args.audit} rows={len(audit)}")
    if not features.empty:
        print("window counts:", features["window_months"].value_counts().sort_index().to_dict())
        print("labels:", features.groupby("window_months")["survived_2025"].agg(["count", "sum"]).to_dict("index"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
