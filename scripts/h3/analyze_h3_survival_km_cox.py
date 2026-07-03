#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
H2 survival analysis with Kaplan-Meier curves and Cox regressions.

Research question:
Does longer company dominance relate to higher project abandonment risk?

Definitions:
- study_end: 2025-12
- event_observed: 1 if the project death month is observed on or before study_end, else 0
- observed_months: calendar months from creation_ym to death/censor month
- dominance_duration: number of observed months with is_dominant == 1
- dominance_share: dominance_duration / observed_months
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.duration.hazard_regression import PHReg
from statsmodels.duration.survfunc import SurvfuncRight, survdiff


PROJECT_ROOT = Path("<PROJECT_ROOT>")
DEFAULT_PROJECT_TABLE = PROJECT_ROOT / "analyse1" / "H2" / "2" / "h2_project_table.csv"
DEFAULT_OUTDIR = PROJECT_ROOT / "analyse1" / "H2" / "2" / "survival_h2"
STUDY_END = pd.Period("2025-12", freq="M")

MODEL_SPECS = [
    {
        "model": "M0_uncontrolled",
        "label": "Only H2 exposure",
        "controls": [],
        "purpose": "baseline association before controls",
    },
    {
        "model": "M1_match_control",
        "label": "Add domain match",
        "controls": ["is_match"],
        "purpose": "control H1 company-project domain match",
    },
    {
        "model": "M2_main_controls",
        "label": "Main controlled model",
        "controls": ["is_match", "C(company_name)", "C(category)"],
        "purpose": "main H2 test with match, company fixed effects, and project-category fixed effects",
    },
    {
        "model": "M3_cohort_robustness",
        "label": "Add creation cohort",
        "controls": ["is_match", "C(company_name)", "C(category)", "creation_year"],
        "purpose": "robustness check for calendar cohort differences",
    },
    {
        "model": "M4_size_sensitivity",
        "label": "Add current size proxies",
        "controls": [
            "is_match",
            "C(company_name)",
            "C(category)",
            "creation_year",
            "log_contributors",
            "log_commits",
        ],
        "purpose": "sensitivity only; size proxies are measured after project evolution and are not used as main controls",
    },
]


def repo_period(value: Any) -> pd.Period | None:
    if pd.isna(value):
        return None
    text = str(value).strip()
    if not text:
        return None
    for fmt in ("%b-%y", "%Y-%m", "%Y/%m"):
        try:
            ts = pd.to_datetime(text, format=fmt)
            return pd.Period(ts, freq="M")
        except Exception:
            pass
    try:
        return pd.Period(pd.to_datetime(text), freq="M")
    except Exception:
        return None


def months_between(start: pd.Period, end: pd.Period) -> int:
    return int(end.ordinal - start.ordinal + 1)


def read_monthly_metrics(metrics_path: Path, start: pd.Period, end: pd.Period) -> tuple[int, int]:
    if not metrics_path.exists():
        return 0, 0
    try:
        df = pd.read_csv(metrics_path, usecols=["year_month", "is_dominant"])
    except Exception:
        return 0, 0
    if df.empty:
        return 0, 0

    ym = pd.PeriodIndex(df["year_month"].astype(str), freq="M")
    df = df.assign(_ym=ym)
    df = df[(df["_ym"] >= start) & (df["_ym"] <= end)].copy()
    if df.empty:
        return 0, 0

    valid_metric_months = int(df["_ym"].nunique())
    dominant_months = int((pd.to_numeric(df["is_dominant"], errors="coerce").fillna(0) > 0).sum())
    return dominant_months, valid_metric_months


def build_survival_sample(project_table: Path) -> pd.DataFrame:
    raw = pd.read_csv(project_table)
    rows: list[dict[str, Any]] = []

    for _, row in raw.iterrows():
        creation = repo_period(row.get("creation_ym"))
        death = repo_period(row.get("death_ym"))
        if creation is None:
            continue

        status = str(row.get("status_in_2025", "")).strip().lower()
        event = int(status != "active" and death is not None and death <= STUDY_END)
        end = death if event else STUDY_END
        if end < creation:
            continue

        observed_months = months_between(creation, end)
        metrics_path = Path(str(row.get("metrics_path", "")))
        dominance_duration, valid_metric_months = read_monthly_metrics(metrics_path, creation, end)
        metrics_found = int(metrics_path.exists())
        has_valid_monthly_metrics = int(valid_metric_months > 0)

        out = row.to_dict()
        out.update(
            {
                "analysis_start_ym": str(creation),
                "analysis_end_ym": str(end),
                "study_end_ym": str(STUDY_END),
                "event_observed": event,
                "observed_months": observed_months,
                "dominance_duration": dominance_duration,
                "dominance_share": dominance_duration / observed_months if observed_months > 0 else np.nan,
                "valid_metric_months_until_end": valid_metric_months,
                "metrics_found_current": metrics_found,
                "has_valid_monthly_metrics": has_valid_monthly_metrics,
            }
        )
        rows.append(out)

    out_df = pd.DataFrame(rows)
    numeric_cols = [
        "observed_months",
        "event_observed",
        "dominance_duration",
        "dominance_share",
        "is_match",
        "creation_year",
        "log_contributors",
        "log_commits",
    ]
    for col in numeric_cols:
        if col in out_df.columns:
            out_df[col] = pd.to_numeric(out_df[col], errors="coerce")
    return out_df


def two_group_by_median(series: pd.Series, name: str) -> pd.Series:
    med = float(series.median())
    if not math.isfinite(med):
        med = 0.0
    return pd.Series(
        np.where(series <= med, f"low {name} (<= {med:.3g})", f"high {name} (> {med:.3g})"),
        index=series.index,
    )


def save_km_plot(df: pd.DataFrame, group_col: str, title: str, out_png: Path) -> pd.DataFrame:
    summary_rows = []
    plt.figure(figsize=(8.5, 5.2))

    for group_name, gdf in df.groupby(group_col):
        if gdf.empty:
            continue
        surv = SurvfuncRight(gdf["observed_months"], gdf["event_observed"])
        plt.step(surv.surv_times, surv.surv_prob, where="post", label=f"{group_name}, n={len(gdf)}")
        summary_rows.append(
            {
                "group_variable": group_col,
                "group": group_name,
                "n": len(gdf),
                "events": int(gdf["event_observed"].sum()),
                "censored": int((1 - gdf["event_observed"]).sum()),
                "mean_observed_months": float(gdf["observed_months"].mean()),
                "mean_dominance_duration": float(gdf["dominance_duration"].mean()),
                "mean_dominance_share": float(gdf["dominance_share"].mean()),
            }
        )

    plt.xlabel("Observed project months")
    plt.ylabel("Survival probability")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_png, dpi=180)
    plt.close()
    return pd.DataFrame(summary_rows)


def run_logrank(df: pd.DataFrame, group_col: str) -> dict[str, Any]:
    try:
        stat, p_value = survdiff(df["observed_months"], df["event_observed"], df[group_col])
        return {"group_variable": group_col, "chisq": float(stat), "p_value": float(p_value), "n": len(df)}
    except Exception as exc:
        return {
            "group_variable": group_col,
            "chisq": np.nan,
            "p_value": np.nan,
            "n": len(df),
            "note": f"{type(exc).__name__}: {exc}",
        }


def term_column(term: str) -> str:
    if term.startswith("C(") and term.endswith(")"):
        return term[2:-1]
    return term


def available_controls(df: pd.DataFrame, controls: list[str]) -> list[str]:
    out = []
    for term in controls:
        col = term_column(term)
        if col not in df.columns:
            continue
        if df[col].nunique(dropna=True) <= 1:
            continue
        out.append(term)
    return out


def cox_formula(df: pd.DataFrame, exposure: str, controls: list[str]) -> str:
    terms = [exposure] + available_controls(df, controls)
    return "observed_months ~ " + " + ".join(terms)


def run_cox(df: pd.DataFrame, exposure: str, controls: list[str] | None = None) -> tuple[pd.DataFrame, str, int, int]:
    controls = controls or []
    needed = ["observed_months", "event_observed", exposure]
    needed.extend([term_column(term) for term in controls if term_column(term) in df.columns])
    model_df = df.dropna(subset=needed).copy()
    formula = cox_formula(model_df, exposure, controls)
    events = int(model_df["event_observed"].sum()) if "event_observed" in model_df else 0
    try:
        model = PHReg.from_formula(formula, status=model_df["event_observed"], data=model_df)
        res = model.fit()
        params = pd.Series(res.params, index=res.model.exog_names)
        bse = pd.Series(res.bse, index=res.model.exog_names)
        zvals = pd.Series(res.tvalues, index=res.model.exog_names)
        pvals = pd.Series(res.pvalues, index=res.model.exog_names)
        out = pd.DataFrame(
            {
                "term": params.index,
                "coef": params.values,
                "std_err": bse.values,
                "z_value": zvals.values,
                "p_value": pvals.values,
                "hazard_ratio": np.exp(params.values),
            }
        )
        if exposure == "dominance_duration":
            out["hazard_ratio_per_12_months"] = np.nan
            out.loc[out["term"] == exposure, "hazard_ratio_per_12_months"] = np.exp(
                out.loc[out["term"] == exposure, "coef"] * 12
            )
        if exposure == "dominance_share":
            out["hazard_ratio_per_10pp"] = np.nan
            out.loc[out["term"] == exposure, "hazard_ratio_per_10pp"] = np.exp(
                out.loc[out["term"] == exposure, "coef"] * 0.1
            )
        return out, formula, len(model_df), events
    except Exception as exc:
        return (
            pd.DataFrame(
                [
                    {
                        "term": exposure,
                        "coef": np.nan,
                        "std_err": np.nan,
                        "z_value": np.nan,
                        "p_value": np.nan,
                        "hazard_ratio": np.nan,
                        "note": f"{type(exc).__name__}: {exc}",
                    }
                ]
            ),
            formula,
            len(model_df),
            events,
        )


def run_cox_model_set(df: pd.DataFrame, exposures: list[str]) -> pd.DataFrame:
    rows = []
    for exposure in exposures:
        for spec in MODEL_SPECS:
            result, formula, n, events = run_cox(df, exposure, spec["controls"])
            exposure_row = result[result["term"] == exposure]
            row = exposure_row.iloc[0].to_dict() if not exposure_row.empty else result.iloc[0].to_dict()
            rows.append(
                {
                    "model": spec["model"],
                    "label": spec["label"],
                    "exposure": exposure,
                    "n": n,
                    "events": events,
                    "formula": formula,
                    "purpose": spec["purpose"],
                    **row,
                }
            )
    return pd.DataFrame(rows)


def save_cox_forest_plot(model_comparison: pd.DataFrame, out_png: Path) -> None:
    plot_df = model_comparison[model_comparison["model"].isin(["M0_uncontrolled", "M1_match_control", "M2_main_controls", "M3_cohort_robustness", "M4_size_sensitivity"])].copy()
    plot_df = plot_df[plot_df["hazard_ratio"].notna()].copy()
    if plot_df.empty:
        return

    plot_df["exposure_label"] = np.where(
        plot_df["exposure"].eq("dominance_duration"),
        "Dominance duration",
        "Dominance share",
    )
    plot_df["model_label"] = plot_df["model"].str.replace("_", " ", regex=False)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=False)
    for ax, exposure in zip(axes, ["dominance_duration", "dominance_share"]):
        sub = plot_df[plot_df["exposure"].eq(exposure)].copy()
        sub = sub.iloc[::-1].reset_index(drop=True)
        y = np.arange(len(sub))
        ax.scatter(sub["hazard_ratio"], y, color="#4c78a8", s=45, zorder=3)
        if "coef" in sub and "std_err" in sub:
            low = np.exp(sub["coef"] - 1.96 * sub["std_err"])
            high = np.exp(sub["coef"] + 1.96 * sub["std_err"])
            ax.hlines(y, low, high, color="#4c78a8", alpha=0.75, linewidth=1.8)
        ax.axvline(1.0, color="#555555", linestyle="--", linewidth=1)
        ax.set_yticks(y)
        ax.set_yticklabels(sub["model_label"])
        ax.set_xscale("log")
        ax.set_xlabel("Hazard ratio, log scale")
        ax.set_title("Duration" if exposure == "dominance_duration" else "Share")
        ax.grid(axis="x", alpha=0.25)

    fig.suptitle("H2 Cox robustness: company dominance and project death risk")
    fig.tight_layout()
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run H2 KM and Cox survival analyses.")
    parser.add_argument("--project-table", type=Path, default=DEFAULT_PROJECT_TABLE)
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR)
    parser.add_argument("--include-empty-metrics", action="store_true", help="Include projects with metrics files but no valid monthly rows.")
    args = parser.parse_args()

    args.outdir.mkdir(parents=True, exist_ok=True)

    source_rows = len(pd.read_csv(args.project_table))
    sample_all = build_survival_sample(args.project_table)
    sample_all.to_csv(args.outdir / "h2_survival_project_sample_all.csv", index=False)

    sample = sample_all[sample_all["metrics_found_current"] == 1].copy()
    if not args.include_empty_metrics:
        sample = sample[sample["has_valid_monthly_metrics"] == 1].copy()
    sample = sample.dropna(subset=["observed_months", "event_observed", "dominance_share"]).copy()
    sample = sample[sample["observed_months"] > 0].copy()

    sample["duration_group"] = two_group_by_median(sample["dominance_duration"], "dominance duration")
    sample["share_group"] = two_group_by_median(sample["dominance_share"], "dominance share")
    sample.to_csv(args.outdir / "h2_survival_project_sample_model.csv", index=False)

    km_duration_summary = save_km_plot(
        sample,
        "duration_group",
        "Kaplan-Meier survival by company dominance duration",
        args.outdir / "h2_km_dominance_duration.png",
    )
    km_share_summary = save_km_plot(
        sample,
        "share_group",
        "Kaplan-Meier survival by company dominance share",
        args.outdir / "h2_km_dominance_share.png",
    )
    pd.concat([km_duration_summary, km_share_summary], ignore_index=True).to_csv(
        args.outdir / "h2_km_group_summary.csv", index=False
    )

    pd.DataFrame([run_logrank(sample, "duration_group"), run_logrank(sample, "share_group")]).to_csv(
        args.outdir / "h2_logrank_tests.csv", index=False
    )

    main_controls = MODEL_SPECS[2]["controls"]
    cox_duration, duration_formula, duration_n, duration_events = run_cox(sample, "dominance_duration", main_controls)
    cox_share, share_formula, share_n, share_events = run_cox(sample, "dominance_share", main_controls)
    cox_duration.to_csv(args.outdir / "h2_cox_dominance_duration.csv", index=False)
    cox_share.to_csv(args.outdir / "h2_cox_dominance_share.csv", index=False)
    cox_model_comparison = run_cox_model_set(sample, ["dominance_duration", "dominance_share"])
    cox_model_comparison.to_csv(args.outdir / "h2_cox_model_comparison.csv", index=False)
    save_cox_forest_plot(cox_model_comparison, args.outdir / "h2_cox_forest.png")

    event_count = int(sample["event_observed"].sum())
    censored_count = int((1 - sample["event_observed"]).sum())
    duration_row = cox_duration[cox_duration["term"] == "dominance_duration"]
    share_row = cox_share[cox_share["term"] == "dominance_share"]

    def fmt_row(row_df: pd.DataFrame, exposure: str) -> str:
        if row_df.empty:
            return f"{exposure}: unavailable"
        row = row_df.iloc[0]
        if pd.isna(row.get("hazard_ratio")):
            return f"{exposure}: Cox failed ({row.get('note', '')})"
        extra = ""
        if exposure == "dominance_duration" and "hazard_ratio_per_12_months" in row.index:
            extra = f", HR per 12 months={row['hazard_ratio_per_12_months']:.4f}"
        if exposure == "dominance_share" and "hazard_ratio_per_10pp" in row.index:
            extra = f", HR per 10pp={row['hazard_ratio_per_10pp']:.4f}"
        return (
            f"{exposure}: coef={row['coef']:.6f}, HR={row['hazard_ratio']:.4f}"
            f"{extra}, p={row['p_value']:.6g}"
        )

    control_notes = [
        "H2 control variable notes",
        "",
        "Main model:",
        "Surv(observed_months, event_observed) ~ dominance_duration + is_match + C(company_name) + C(category)",
        "",
        "Control choices:",
        "- is_match: controls whether company domain and project category match, inherited from H1.",
        "- C(company_name): company fixed effects, controlling stable cross-company differences such as company strategy, ecosystem, and baseline resources.",
        "- C(category): project-category fixed effects, controlling differences among infrastructure, language/tooling, application, AI/data, and other project domains.",
        "",
        "Robustness/sensitivity:",
        "- dominance_share is used as an alternative H2 exposure because dominance_duration mechanically grows with observed time.",
        "- creation_year is added in M3 to check whether project cohort differences change the result.",
        "- log_contributors and log_commits are added only in M4 sensitivity, not in the main model, because they are current/project-evolution outcomes and may be post-treatment controls.",
        "",
        "Variables deliberately not used as ordinary controls:",
        "- observed_months is the Cox time outcome, not an X-side control.",
        "- event_observed is the Cox event indicator, not an X-side control.",
        "- dominance_duration and dominance_share are not put in the same model because they measure the same mechanism and are mechanically related.",
    ]
    (args.outdir / "h2_control_variable_notes.txt").write_text("\n".join(control_notes) + "\n", encoding="utf-8")

    report = [
        "H2 survival analysis: company dominance duration/share",
        f"Study end month: {STUDY_END}",
        "",
        "Sample construction",
        f"Projects in h2_project_table: {source_rows}",
        f"Projects with parseable creation month: {len(sample_all)}",
        f"Projects with metrics file: {int(sample_all['metrics_found_current'].sum())}",
        f"Projects in model sample: {len(sample)}",
        f"Observed death events: {event_count}",
        f"Right-censored projects: {censored_count}",
        f"Excluded missing/empty monthly metrics: {len(sample_all) - len(sample)}",
        "",
        "Variable definitions",
        "dominance_duration = count of observed months with is_dominant == 1.",
        "dominance_share = dominance_duration / observed_months.",
        "observed_months = creation_ym to death_ym if event observed, otherwise creation_ym to 2025-12.",
        "",
        "Kaplan-Meier",
        f"Duration KM PNG: {args.outdir / 'h2_km_dominance_duration.png'}",
        f"Share KM PNG: {args.outdir / 'h2_km_dominance_share.png'}",
        f"Log-rank CSV: {args.outdir / 'h2_logrank_tests.csv'}",
        "",
        "Cox models",
        f"Duration formula: {duration_formula}",
        f"Duration model n={duration_n}, events={duration_events}",
        fmt_row(duration_row, "dominance_duration"),
        f"Share formula: {share_formula}",
        f"Share model n={share_n}, events={share_events}",
        fmt_row(share_row, "dominance_share"),
        f"Model comparison CSV: {args.outdir / 'h2_cox_model_comparison.csv'}",
        f"Cox forest PNG: {args.outdir / 'h2_cox_forest.png'}",
        f"Control notes: {args.outdir / 'h2_control_variable_notes.txt'}",
        "",
        "Output files",
        f"Model sample: {args.outdir / 'h2_survival_project_sample_model.csv'}",
        f"Cox duration: {args.outdir / 'h2_cox_dominance_duration.csv'}",
        f"Cox share: {args.outdir / 'h2_cox_dominance_share.csv'}",
    ]
    (args.outdir / "h2_survival_report.txt").write_text("\n".join(report) + "\n", encoding="utf-8")

    print("\n".join(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
