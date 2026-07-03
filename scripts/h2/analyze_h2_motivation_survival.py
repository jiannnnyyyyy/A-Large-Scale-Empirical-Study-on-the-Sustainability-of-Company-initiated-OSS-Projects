#!/usr/bin/env python3
"""Analyze H2 motivation categories against project survival.

The paper tests H2 with contingency tables and chi-square tests over the
three motivation categories: economic, technological, and social.
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from typing import Any

import pandas as pd
from scipy.stats import chi2_contingency, fisher_exact

try:
    import matplotlib.pyplot as plt
except Exception:  # pragma: no cover - plotting is optional
    plt = None


REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = REPO_ROOT / "results" / "h2"
DEFAULT_CODING = RESULTS_DIR / "h2_motivation_coding_standardized.csv"
DEFAULT_PROJECT_TABLE = RESULTS_DIR / "h2_survival_project_status.csv"
DEFAULT_CONTINGENCY = RESULTS_DIR / "h2_motivation_status_contingency.csv"
DEFAULT_CATEGORY_STATS = RESULTS_DIR / "h2_motivation_category_survival_rates.csv"
DEFAULT_CHI = RESULTS_DIR / "h2_motivation_chi_square.csv"
DEFAULT_BINARY = RESULTS_DIR / "h2_economic_vs_other_survival_test.csv"
DEFAULT_SUBCATEGORY = RESULTS_DIR / "h2_motivation_subcategory_status_contingency.csv"
DEFAULT_REPORT = RESULTS_DIR / "h2_motivation_survival_report.md"
DEFAULT_FIGURE = REPO_ROOT / "figures" / "h2" / "h2_motivation_status_distribution.png"

CATEGORY_ORDER = ["economic", "technological", "social"]
STATUS_ORDER = ["Inactive", "Active"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coding", type=Path, default=DEFAULT_CODING)
    parser.add_argument(
        "--project-table",
        type=Path,
        default=None,
        help="Optional table with repo_full_name plus status_in_2025 or survived_2025; used when the coding table has no survival label.",
    )
    parser.add_argument("--contingency-output", type=Path, default=DEFAULT_CONTINGENCY)
    parser.add_argument("--category-stats-output", type=Path, default=DEFAULT_CATEGORY_STATS)
    parser.add_argument("--chi-output", type=Path, default=DEFAULT_CHI)
    parser.add_argument("--binary-output", type=Path, default=DEFAULT_BINARY)
    parser.add_argument("--subcategory-output", type=Path, default=DEFAULT_SUBCATEGORY)
    parser.add_argument("--report-output", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--figure-output", type=Path, default=DEFAULT_FIGURE)
    parser.add_argument("--no-figure", action="store_true")
    return parser.parse_args()


def normalize_status(value: Any, survived: Any = None) -> str:
    if survived is not None and str(survived).strip() != "":
        try:
            return "Active" if int(float(str(survived))) == 1 else "Inactive"
        except ValueError:
            pass
    text = str(value or "").strip().lower()
    if text in {"active", "survived", "alive", "1", "true"}:
        return "Active"
    if text in {"inactive", "not_survived", "dead", "0", "false"}:
        return "Inactive"
    return ""


def read_table(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def attach_survival(coding: pd.DataFrame, project_table: Path | None) -> pd.DataFrame:
    frame = coding.copy()
    if "status_in_2025" not in frame:
        frame["status_in_2025"] = ""
    if "survived_2025" not in frame:
        frame["survived_2025"] = ""
    frame["status_in_2025"] = [
        normalize_status(status, survived)
        for status, survived in zip(frame["status_in_2025"], frame["survived_2025"])
    ]
    if frame["status_in_2025"].isin(STATUS_ORDER).all():
        return frame
    if project_table is None:
        candidate = DEFAULT_PROJECT_TABLE
        project_table = candidate if candidate.exists() else None
    if project_table is None:
        missing = int((~frame["status_in_2025"].isin(STATUS_ORDER)).sum())
        raise SystemExit(
            f"The coding table does not contain complete survival labels. "
            f"Provide --project-table with repo_full_name and status columns. Missing rows: {missing}."
        )
    status_frame = read_table(project_table)
    keep = [col for col in ["repo_full_name", "status_in_2025", "survived_2025"] if col in status_frame.columns]
    if "repo_full_name" not in keep:
        raise SystemExit("Project table must contain repo_full_name.")
    status_frame = status_frame[keep].drop_duplicates("repo_full_name")
    frame = frame.drop(columns=[col for col in ["status_in_2025", "survived_2025"] if col in frame.columns])
    frame = frame.merge(status_frame, on="repo_full_name", how="left")
    if "survived_2025" not in frame:
        frame["survived_2025"] = ""
    frame["status_in_2025"] = [
        normalize_status(status, survived)
        for status, survived in zip(frame.get("status_in_2025", ""), frame.get("survived_2025", ""))
    ]
    return frame


def cramers_v(chi2: float, n: int, rows: int, cols: int) -> float:
    denom = n * max(1, min(rows - 1, cols - 1))
    return math.sqrt(chi2 / denom) if denom else math.nan


def write_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)


def contingency(frame: pd.DataFrame, row_col: str) -> pd.DataFrame:
    table = pd.crosstab(frame[row_col], frame["status_in_2025"])
    for status in STATUS_ORDER:
        if status not in table:
            table[status] = 0
    if row_col == "motivation_category":
        table = table.reindex(CATEGORY_ORDER).fillna(0).astype(int)
    else:
        table = table.sort_index()
    table = table[STATUS_ORDER]
    table.index.name = row_col
    return table.reset_index()


def category_stats(table: pd.DataFrame) -> pd.DataFrame:
    out = table.copy()
    out["n"] = out["Inactive"] + out["Active"]
    out["survival_rate"] = out["Active"] / out["n"].replace(0, pd.NA)
    out["inactive_rate"] = out["Inactive"] / out["n"].replace(0, pd.NA)
    return out


def chi_square_row(table: pd.DataFrame, row_var: str) -> dict[str, Any]:
    values = table[STATUS_ORDER].to_numpy(dtype=float)
    chi2, p_value, dof, expected = chi2_contingency(values)
    return {
        "row_var": row_var,
        "col_var": "status_in_2025",
        "n": int(values.sum()),
        "chi2": float(chi2),
        "p_value": float(p_value),
        "dof": int(dof),
        "min_expected": float(expected.min()),
        "cramers_v": cramers_v(float(chi2), int(values.sum()), values.shape[0], values.shape[1]),
    }


def economic_binary_test(frame: pd.DataFrame) -> pd.DataFrame:
    work = frame.copy()
    work["economic_motivation"] = work["motivation_category"].eq("economic").map({True: "economic", False: "other"})
    table = pd.crosstab(work["economic_motivation"], work["status_in_2025"]).reindex(["economic", "other"]).fillna(0)
    for status in STATUS_ORDER:
        if status not in table:
            table[status] = 0
    values = table[STATUS_ORDER].to_numpy(dtype=float)
    chi2, p_value, dof, expected = chi2_contingency(values)
    odds_ratio, fisher_p = fisher_exact(values)
    out = table.reset_index()
    out["n"] = out["Inactive"] + out["Active"]
    out["survival_rate"] = out["Active"] / out["n"].replace(0, pd.NA)
    out["chi2"] = float(chi2)
    out["p_value"] = float(p_value)
    out["dof"] = int(dof)
    out["min_expected"] = float(expected.min())
    out["cramers_v"] = cramers_v(float(chi2), int(values.sum()), 2, 2)
    out["odds_ratio"] = float(odds_ratio)
    out["fisher_exact_p"] = float(fisher_p)
    return out


def save_figure(stats_frame: pd.DataFrame, path: Path) -> None:
    if plt is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    plot_frame = stats_frame.set_index("motivation_category").reindex(CATEGORY_ORDER)
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ax.bar(plot_frame.index, plot_frame["Inactive"], label="Inactive", color="#9aa3ad")
    ax.bar(plot_frame.index, plot_frame["Active"], bottom=plot_frame["Inactive"], label="Active", color="#2f6f9f")
    ax.set_xlabel("Motivation category")
    ax.set_ylabel("Projects")
    ax.set_title("H2 project status by motivation category")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def write_report(
    path: Path,
    stats_frame: pd.DataFrame,
    chi: dict[str, Any],
    binary: pd.DataFrame,
    contingency_output: Path,
    category_stats_output: Path,
    chi_output: Path,
    binary_output: Path,
    subcategory_output: Path,
) -> None:
    best = stats_frame.sort_values("survival_rate", ascending=False).iloc[0]
    economic = stats_frame.loc[stats_frame["motivation_category"].eq("economic")].iloc[0]
    supported = bool(best["motivation_category"] == "economic")
    binary_economic = binary.loc[binary["economic_motivation"].eq("economic")].iloc[0]
    binary_other = binary.loc[binary["economic_motivation"].eq("other")].iloc[0]
    lines = [
        "# H2 Motivation and Project Survival",
        "",
        "## Main Three-Category Test",
        f"- Projects analyzed: {chi['n']}.",
        f"- Chi-square test: chi2={chi['chi2']:.4f}, dof={chi['dof']}, p={chi['p_value']:.4g}, Cramer's V={chi['cramers_v']:.4f}.",
        f"- Highest survival rate: {best['motivation_category']} ({best['survival_rate']:.1%}).",
        f"- Economic motivation survival rate: {economic['survival_rate']:.1%}.",
        f"- H2 expectation that economic motivation has the strongest survival outcome is {'supported' if supported else 'not supported'} by the descriptive category ordering.",
        "",
        "## Economic-vs-Other Check",
        f"- Economic projects: n={int(binary_economic['n'])}, survival rate={binary_economic['survival_rate']:.1%}.",
        f"- Other projects: n={int(binary_other['n'])}, survival rate={binary_other['survival_rate']:.1%}.",
        f"- Binary chi-square: chi2={binary_economic['chi2']:.4f}, p={binary_economic['p_value']:.4g}; Fisher exact p={binary_economic['fisher_exact_p']:.4g}.",
        "",
        "## Output Files",
        f"- Category contingency table: {contingency_output}",
        f"- Category survival rates: {category_stats_output}",
        f"- Chi-square summary: {chi_output}",
        f"- Economic-vs-other test: {binary_output}",
        f"- Subcategory contingency table: {subcategory_output}",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = parse_args()
    coding = read_table(args.coding)
    if "motivation_category" not in coding.columns:
        raise SystemExit("Coding table must contain motivation_category.")
    coding["motivation_category"] = coding["motivation_category"].str.strip().str.lower()
    frame = attach_survival(coding, args.project_table)
    frame = frame[
        frame["motivation_category"].isin(CATEGORY_ORDER)
        & frame["status_in_2025"].isin(STATUS_ORDER)
    ].copy()
    if frame.empty:
        raise SystemExit("No rows remain after filtering to known motivation categories and survival status.")

    cont = contingency(frame, "motivation_category")
    stats_frame = category_stats(cont)
    chi = chi_square_row(cont, "motivation_category")
    binary = economic_binary_test(frame)

    write_csv(args.contingency_output, cont)
    write_csv(args.category_stats_output, stats_frame)
    write_csv(args.chi_output, pd.DataFrame([chi]))
    write_csv(args.binary_output, binary)
    if "motivation_subcategory_code" in frame.columns:
        write_csv(args.subcategory_output, contingency(frame, "motivation_subcategory_code"))
    else:
        write_csv(args.subcategory_output, pd.DataFrame())
    if not args.no_figure:
        save_figure(stats_frame, args.figure_output)
    write_report(
        args.report_output,
        stats_frame,
        chi,
        binary,
        args.contingency_output,
        args.category_stats_output,
        args.chi_output,
        args.binary_output,
        args.subcategory_output,
    )

    print(f"rows={len(frame)}")
    print(f"chi2={chi['chi2']}")
    print(f"p_value={chi['p_value']}")
    print(f"cramers_v={chi['cramers_v']}")
    print(f"written={args.contingency_output}")
    print(f"written={args.category_stats_output}")
    print(f"written={args.chi_output}")
    print(f"written={args.binary_output}")
    print(f"written={args.report_output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
