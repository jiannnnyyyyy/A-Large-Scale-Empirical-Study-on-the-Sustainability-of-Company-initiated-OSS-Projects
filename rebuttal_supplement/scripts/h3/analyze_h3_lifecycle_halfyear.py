#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Half-year lifecycle analysis for H2 mechanism exploration.

The script aligns each project's monthly metrics by months since creation and
aggregates them into 6-month lifecycle windows. It then compares active and
inactive projects to see whether company dominance/activity changes differently
across project life stages.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_ROOT = Path("<PROJECT_ROOT>")
DEFAULT_PROJECT_TABLE = PROJECT_ROOT / "analyse1/H2/2/h2_project_table.csv"
DEFAULT_OUTDIR = PROJECT_ROOT / "analyse1/H2/2/lifecycle_h2"
MAX_HALFYEAR = 20


def parse_period(value: Any) -> pd.Period | None:
    if pd.isna(value):
        return None
    text = str(value).strip()
    if not text:
        return None
    for fmt in ("%b-%y", "%Y-%m", "%Y/%m"):
        try:
            return pd.Period(pd.to_datetime(text, format=fmt), freq="M")
        except Exception:
            pass
    try:
        return pd.Period(pd.to_datetime(text), freq="M")
    except Exception:
        return None


def read_project_lifecycle_rows(row: pd.Series) -> list[dict[str, Any]]:
    creation = parse_period(row.get("creation_ym"))
    metrics_path = Path(str(row.get("metrics_path", "")))
    if creation is None or not metrics_path.exists():
        return []

    try:
        mdf = pd.read_csv(metrics_path)
    except Exception:
        return []
    if mdf.empty or "year_month" not in mdf.columns:
        return []

    numeric_cols = [
        "commit_total",
        "developer_total",
        "company_commit_total",
        "company_developer",
        "company_commit_ratio",
        "company_developer_ratio",
        "breadth_modules_company",
        "external_developer_no_bot",
        "is_dominant",
    ]
    for col in numeric_cols:
        if col in mdf.columns:
            mdf[col] = pd.to_numeric(mdf[col], errors="coerce")
        else:
            mdf[col] = np.nan

    rows = []
    status = str(row.get("status_in_2025", "")).strip()
    for mrow in mdf.itertuples(index=False):
        ym = parse_period(getattr(mrow, "year_month"))
        if ym is None or ym < creation:
            continue
        months_since_creation = int(ym.ordinal - creation.ordinal)
        halfyear_index = months_since_creation // 6 + 1
        if halfyear_index > MAX_HALFYEAR:
            continue
        rows.append(
            {
                "company_name": row.get("company_name", ""),
                "repo_full_name": row.get("repo_full_name", ""),
                "status_in_2025": status,
                "survived_2025": int(status.lower() == "active"),
                "creation_ym": str(creation),
                "year_month": str(ym),
                "months_since_creation": months_since_creation,
                "halfyear_index": halfyear_index,
                "commit_total": getattr(mrow, "commit_total"),
                "developer_total": getattr(mrow, "developer_total"),
                "company_commit_total": getattr(mrow, "company_commit_total"),
                "company_developer": getattr(mrow, "company_developer"),
                "company_commit_ratio": getattr(mrow, "company_commit_ratio"),
                "company_developer_ratio": getattr(mrow, "company_developer_ratio"),
                "breadth_modules_company": getattr(mrow, "breadth_modules_company"),
                "external_developer_no_bot": getattr(mrow, "external_developer_no_bot"),
                "is_dominant": getattr(mrow, "is_dominant"),
            }
        )
    return rows


def build_lifecycle_panel(project_table: Path) -> pd.DataFrame:
    projects = pd.read_csv(project_table)
    rows: list[dict[str, Any]] = []
    for _, row in projects.iterrows():
        rows.extend(read_project_lifecycle_rows(row))
    return pd.DataFrame(rows)


def summarize_halfyears(panel: pd.DataFrame) -> pd.DataFrame:
    if panel.empty:
        return pd.DataFrame()

    per_project = (
        panel.groupby(["status_in_2025", "survived_2025", "repo_full_name", "halfyear_index"], as_index=False)
        .agg(
            months_observed=("year_month", "nunique"),
            commit_total_mean=("commit_total", "mean"),
            developer_total_mean=("developer_total", "mean"),
            company_commit_total_mean=("company_commit_total", "mean"),
            company_developer_mean=("company_developer", "mean"),
            company_commit_ratio_mean=("company_commit_ratio", "mean"),
            company_developer_ratio_mean=("company_developer_ratio", "mean"),
            breadth_modules_company_mean=("breadth_modules_company", "mean"),
            external_developer_no_bot_mean=("external_developer_no_bot", "mean"),
            dominant_share_halfyear=("is_dominant", "mean"),
            company_active_share_halfyear=("company_commit_total", lambda s: float((pd.to_numeric(s, errors="coerce").fillna(0) > 0).mean())),
        )
    )

    summary = (
        per_project.groupby(["status_in_2025", "survived_2025", "halfyear_index"], as_index=False)
        .agg(
            projects=("repo_full_name", "nunique"),
            company_commit_ratio_mean=("company_commit_ratio_mean", "mean"),
            company_commit_ratio_median=("company_commit_ratio_mean", "median"),
            dominant_share_mean=("dominant_share_halfyear", "mean"),
            company_active_share_mean=("company_active_share_halfyear", "mean"),
            external_developer_no_bot_mean=("external_developer_no_bot_mean", "mean"),
            developer_total_mean=("developer_total_mean", "mean"),
            company_developer_mean=("company_developer_mean", "mean"),
            breadth_modules_company_mean=("breadth_modules_company_mean", "mean"),
        )
    )
    return summary


def save_line_plot(summary: pd.DataFrame, metric: str, ylabel: str, title: str, out_png: Path) -> None:
    plt.figure(figsize=(8.6, 5.2))
    colors = {"Active": "#2ca02c", "Inactive": "#d62728"}
    for status, gdf in summary.groupby("status_in_2025"):
        gdf = gdf.sort_values("halfyear_index")
        plt.plot(
            gdf["halfyear_index"],
            gdf[metric],
            marker="o",
            linewidth=2,
            markersize=4,
            color=colors.get(str(status), None),
            label=f"{status} projects",
        )
    plt.xlabel("Half-year since project creation")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.xticks(range(1, int(summary["halfyear_index"].max()) + 1))
    plt.grid(axis="y", alpha=0.25)
    plt.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(out_png, dpi=180)
    plt.close()


def save_four_panel(summary: pd.DataFrame, out_png: Path) -> None:
    metrics = [
        ("company_active_share_mean", "Company active share", "Company active months"),
        ("dominant_share_mean", "Dominance share", "Dominant months"),
        ("company_commit_ratio_mean", "Company commit ratio", "Company commit ratio"),
        ("external_developer_no_bot_mean", "External developers", "External developers, no bots"),
    ]
    colors = {"Active": "#2ca02c", "Inactive": "#d62728"}
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    for ax, (metric, ylabel, title) in zip(axes.ravel(), metrics):
        for status, gdf in summary.groupby("status_in_2025"):
            gdf = gdf.sort_values("halfyear_index")
            ax.plot(
                gdf["halfyear_index"],
                gdf[metric],
                marker="o",
                linewidth=2,
                markersize=3.5,
                color=colors.get(str(status), None),
                label=str(status),
            )
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.25)
    for ax in axes[-1, :]:
        ax.set_xlabel("Half-year since project creation")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False)
    fig.suptitle("H2 lifecycle activity by project status", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Build H2 half-year lifecycle summaries and plots.")
    parser.add_argument("--project-table", type=Path, default=DEFAULT_PROJECT_TABLE)
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR)
    args = parser.parse_args()

    args.outdir.mkdir(parents=True, exist_ok=True)

    panel = build_lifecycle_panel(args.project_table)
    panel_path = args.outdir / "h2_lifecycle_halfyear_panel.csv"
    summary_path = args.outdir / "h2_lifecycle_halfyear_summary.csv"
    panel.to_csv(panel_path, index=False)

    summary = summarize_halfyears(panel)
    summary.to_csv(summary_path, index=False)

    if not summary.empty:
        save_four_panel(summary, args.outdir / "h2_lifecycle_halfyear_activity_panel.png")
        save_line_plot(
            summary,
            "company_active_share_mean",
            "Share of months with company commits",
            "Company activity across project lifecycle",
            args.outdir / "h2_lifecycle_company_active_share.png",
        )
        save_line_plot(
            summary,
            "dominant_share_mean",
            "Share of months dominated by focal company",
            "Company dominance across project lifecycle",
            args.outdir / "h2_lifecycle_dominant_share.png",
        )
        save_line_plot(
            summary,
            "external_developer_no_bot_mean",
            "Mean unique external developers, no bots",
            "External developer activity across project lifecycle",
            args.outdir / "h2_lifecycle_external_developer_no_bot.png",
        )

    report = [
        "H2 half-year lifecycle analysis",
        f"Monthly panel rows: {len(panel)}",
        f"Projects in panel: {panel['repo_full_name'].nunique() if not panel.empty else 0}",
        f"Half-year summary rows: {len(summary)}",
        "",
        f"Panel CSV: {panel_path}",
        f"Summary CSV: {summary_path}",
        f"Activity panel PNG: {args.outdir / 'h2_lifecycle_halfyear_activity_panel.png'}",
        f"Company activity PNG: {args.outdir / 'h2_lifecycle_company_active_share.png'}",
        f"Dominance PNG: {args.outdir / 'h2_lifecycle_dominant_share.png'}",
        f"External developer PNG: {args.outdir / 'h2_lifecycle_external_developer_no_bot.png'}",
    ]
    report_path = args.outdir / "h2_lifecycle_halfyear_report.txt"
    report_path.write_text("\n".join(report) + "\n", encoding="utf-8")
    print("\n".join(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
