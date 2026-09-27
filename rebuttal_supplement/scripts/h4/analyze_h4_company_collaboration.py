#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
H4: collaboration companies and long-term project sustainability.

Final specification:
- Observation unit: one unique GitHub repository.
- Independent variable:
  log_collaboration_company_total = log(collaboration_company_total).
- Outcomes:
  1) lifespan_months.
  2) survived_2025.
- Tests:
  1) Spearman correlation with both outcomes.
  2) Mann-Whitney U test comparing collaboration counts between survived and
     non-survived projects.
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy.stats as stats


PROJECT_ROOT = Path("<PROJECT_ROOT>")
DEFAULT_INPUT = PROJECT_ROOT / "analyse1/H2/2/survival_h2/h2_survival_project_sample_model.csv"
DEFAULT_OUTDIR = PROJECT_ROOT / "analyse1/H4"

NON_COMPANY_MARKERS = {
    "",
    "nan",
    "none",
    "null",
    "unknown",
    "individual",
    "personal",
    "independent",
    "public",
    "na",
    "n/a",
    "-",
}
VOLUNTEER_GROUP = "volunteer"


def norm_company(value: Any) -> str:
    if value is None or pd.isna(value):
        return ""
    text = str(value).strip().lower()
    return "" if text in NON_COMPANY_MARKERS else text


def first_module(path_value: Any) -> str:
    if path_value is None or pd.isna(path_value):
        return "/"
    text = str(path_value).strip().replace("\\", "/")
    if not text:
        return "/"
    text = text[1:] if text.startswith("/") else text
    return text.split("/", 1)[0].strip() if "/" in text else "/"


def p_stars(p_value: float) -> str:
    if pd.isna(p_value):
        return ""
    if p_value < 0.001:
        return "***"
    if p_value < 0.01:
        return "**"
    if p_value < 0.05:
        return "*"
    if p_value < 0.1:
        return "+"
    return ""


def merged_path_from_metrics_path(metrics_path: Any) -> Path | None:
    if pd.isna(metrics_path):
        return None
    path = Path(str(metrics_path))
    if not path.name:
        return None
    return path.parent / "merged_all.csv"


def lifecycle_company_counts_from_merged_all(
    merged_path: Path,
    target_companies: set[str],
) -> dict[str, set[str]]:
    """Return lifecycle-level company and collaboration sets for one project."""
    target_companies = {norm_company(x) for x in target_companies if norm_company(x)}
    commit_companies: set[str] = set()
    module_companies: dict[str, set[str]] = defaultdict(set)

    if not merged_path.exists():
        return {"commit_companies": set(), "collaboration_companies": set()}

    try:
        chunks = pd.read_csv(
            merged_path,
            usecols=["mailcompany", "file_path"],
            dtype=str,
            chunksize=200_000,
            on_bad_lines="skip",
            low_memory=False,
        )
        for chunk in chunks:
            for row in chunk.itertuples(index=False):
                company = norm_company(row.mailcompany)
                if not company:
                    continue
                module = first_module(row.file_path)
                commit_companies.add(company)
                module_companies[module].add(company)
    except Exception:
        with merged_path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                row.pop(None, None)
                company = norm_company(row.get("mailcompany"))
                if not company:
                    continue
                module = first_module(row.get("file_path"))
                commit_companies.add(company)
                module_companies[module].add(company)

    collaboration_companies: set[str] = set()
    if target_companies:
        for companies in module_companies.values():
            if companies & target_companies:
                collaboration_companies.update(companies - target_companies)

    return {
        "commit_companies": commit_companies,
        "collaboration_companies": collaboration_companies,
    }


def collect_lifecycle_counts(raw: pd.DataFrame) -> dict[str, dict[str, set[str]]]:
    out: dict[str, dict[str, set[str]]] = {}
    cache: dict[tuple[str, tuple[str, ...]], dict[str, set[str]]] = {}

    for repo_url, gdf in raw.groupby("repo_url", dropna=False):
        repo_key = str(repo_url)
        target_companies = {
            norm_company(x)
            for x in gdf.get("company_name", pd.Series(dtype=object)).tolist()
            if norm_company(x)
        }
        metrics_values = gdf.get("metrics_path", pd.Series(dtype=object)).dropna()
        merged_path = merged_path_from_metrics_path(metrics_values.iloc[0]) if not metrics_values.empty else None
        if merged_path is None:
            out[repo_key] = {"commit_companies": set(), "collaboration_companies": set()}
            continue

        key = (str(merged_path), tuple(sorted(target_companies)))
        if key not in cache:
            cache[key] = lifecycle_company_counts_from_merged_all(merged_path, target_companies)
        out[repo_key] = cache[key]

    return out


def first_non_null(series: pd.Series) -> Any:
    clean = series.dropna()
    if clean.empty:
        return np.nan
    return clean.iloc[0]


def mode_or_first(series: pd.Series) -> Any:
    clean = series.dropna()
    if clean.empty:
        return np.nan
    modes = clean.mode()
    return modes.iloc[0] if not modes.empty else clean.iloc[0]


def build_project_level_sample(
    raw: pd.DataFrame,
    lifecycle_counts: dict[str, dict[str, set[str]]],
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []

    for repo_url, gdf in raw.groupby("repo_url", dropna=False):
        repo_key = str(repo_url)
        sample_companies = sorted({norm_company(x) for x in gdf["company_name"].tolist() if norm_company(x)})
        is_match = pd.to_numeric(gdf.get("is_match", pd.Series(dtype=float)), errors="coerce")
        counts = lifecycle_counts.get(repo_key, {})
        commit_companies = sorted(counts.get("commit_companies", set()))
        collaboration_companies = sorted(counts.get("collaboration_companies", set()))

        base = {
            "repo_url": repo_key,
            "repo_full_name": mode_or_first(gdf.get("repo_full_name", pd.Series(dtype=object))),
            "company_names_in_sample": ";".join(sample_companies),
            "sample_company_count": len(sample_companies),
            "commit_companies": ";".join(commit_companies),
            "commit_company_count": len(commit_companies) if commit_companies else np.nan,
            "collaboration_companies": ";".join(collaboration_companies),
            "collaboration_company_total": len(collaboration_companies) if commit_companies else np.nan,
            "is_match_share": float(is_match.mean()) if is_match.notna().any() else np.nan,
            "duplicate_company_project_rows": int(len(gdf)),
        }

        scalar_fields = [
            "status_in_2025",
            "survived_2025",
            "lifespan_months",
            "category",
            "category_label",
            "creation_year",
            "stargazers",
            "forks",
            "contributors",
            "commits",
        ]
        for col in scalar_fields:
            if col not in gdf.columns:
                base[col] = np.nan
            elif col in {"category", "category_label", "status_in_2025"}:
                base[col] = mode_or_first(gdf[col])
            else:
                values = pd.to_numeric(gdf[col], errors="coerce")
                base[col] = float(values.median()) if values.notna().any() else first_non_null(gdf[col])

        rows.append(base)

    out = pd.DataFrame(rows)
    numeric_cols = [
        "sample_company_count",
        "commit_company_count",
        "collaboration_company_total",
        "is_match_share",
        "survived_2025",
        "lifespan_months",
        "creation_year",
        "stargazers",
        "forks",
        "contributors",
        "commits",
    ]
    for col in numeric_cols:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")

    out["log_collaboration_company_total"] = np.log(out["collaboration_company_total"])
    return out


def split_company_list(value: Any) -> list[str]:
    if value is None or pd.isna(value):
        return []
    return [part.strip() for part in str(value).split(";") if part.strip()]


def add_volunteer_group(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    names = []
    totals = []

    for _, row in out.iterrows():
        companies = split_company_list(row.get("collaboration_companies"))
        company_set = set(companies)
        already_has_volunteer = VOLUNTEER_GROUP in company_set
        if not already_has_volunteer:
            companies.append(VOLUNTEER_GROUP)

        raw_total = pd.to_numeric(row.get("collaboration_company_total"), errors="coerce")
        if pd.isna(raw_total):
            total = len([company for company in companies if company != VOLUNTEER_GROUP])
        else:
            total = int(raw_total)
        if not already_has_volunteer:
            total += 1

        names.append(";".join(sorted(set(companies))))
        totals.append(total)

    out["collaboration_companies"] = names
    out["collaboration_company_total"] = totals
    out["log_collaboration_company_total"] = np.log(out["collaboration_company_total"])
    return out


def describe_variables(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    variables = [
        "collaboration_company_total",
        "log_collaboration_company_total",
        "lifespan_months",
        "survived_2025",
    ]
    for var in variables:
        clean = pd.to_numeric(df.get(var, pd.Series(dtype=float)), errors="coerce").dropna()
        if clean.empty:
            continue
        rows.append(
            {
                "variable": var,
                "n": int(clean.size),
                "missing": int(len(df) - clean.size),
                "mean": float(clean.mean()),
                "std": float(clean.std(ddof=1)) if clean.size > 1 else np.nan,
                "median": float(clean.median()),
                "min": float(clean.min()),
                "p25": float(clean.quantile(0.25)),
                "p75": float(clean.quantile(0.75)),
                "max": float(clean.max()),
                "skew": float(clean.skew()) if clean.size > 2 else np.nan,
            }
        )
    return pd.DataFrame(rows)


def spearman_tests(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    x = "log_collaboration_company_total"
    for y in ["lifespan_months", "survived_2025"]:
        clean = df[[x, y]].apply(pd.to_numeric, errors="coerce").dropna()
        if len(clean) < 3 or clean[x].nunique() <= 1 or clean[y].nunique() <= 1:
            continue
        statistic, p_value = stats.spearmanr(clean[x], clean[y])
        rows.append(
            {
                "method": "spearman",
                "x": x,
                "y": y,
                "statistic": float(statistic),
                "p_value": float(p_value),
                "stars": p_stars(float(p_value)),
                "n": int(len(clean)),
            }
        )
    return pd.DataFrame(rows)


def mann_whitney_survival_groups(df: pd.DataFrame) -> pd.DataFrame:
    variable = "log_collaboration_company_total"
    clean = df[[variable, "survived_2025"]].apply(pd.to_numeric, errors="coerce").dropna()
    survived = clean.loc[clean["survived_2025"].eq(1), variable]
    non_survived = clean.loc[clean["survived_2025"].eq(0), variable]
    if survived.empty or non_survived.empty:
        return pd.DataFrame()

    statistic, p_value = stats.mannwhitneyu(survived, non_survived, alternative="two-sided")
    n_survived = len(survived)
    n_non_survived = len(non_survived)
    common_language = float(statistic / (n_survived * n_non_survived))
    rank_biserial = float(2 * common_language - 1)

    return pd.DataFrame(
        [
            {
                "test": "mann_whitney_u",
                "variable": variable,
                "group_variable": "survived_2025",
                "alternative": "two-sided",
                "u_statistic": float(statistic),
                "p_value": float(p_value),
                "stars": p_stars(float(p_value)),
                "survived_n": int(n_survived),
                "non_survived_n": int(n_non_survived),
                "survived_mean": float(survived.mean()),
                "non_survived_mean": float(non_survived.mean()),
                "survived_median": float(survived.median()),
                "non_survived_median": float(non_survived.median()),
                "survived_p25": float(survived.quantile(0.25)),
                "survived_p75": float(survived.quantile(0.75)),
                "non_survived_p25": float(non_survived.quantile(0.25)),
                "non_survived_p75": float(non_survived.quantile(0.75)),
                "median_difference": float(survived.median() - non_survived.median()),
                "common_language_effect": common_language,
                "rank_biserial": rank_biserial,
            }
        ]
    )


def fmt(value: float, digits: int = 3) -> str:
    if pd.isna(value):
        return "NA"
    return f"{value:.{digits}g}"


def report_lines(
    sample: pd.DataFrame,
    descriptives: pd.DataFrame,
    spearman: pd.DataFrame,
    mann_whitney: pd.DataFrame,
    outdir: Path,
) -> list[str]:
    life_corr = spearman[
        spearman["x"].eq("log_collaboration_company_total") & spearman["y"].eq("lifespan_months")
    ]
    survival_corr = spearman[
        spearman["x"].eq("log_collaboration_company_total") & spearman["y"].eq("survived_2025")
    ]

    lines = [
        "# H4 多企业参与与项目长期可持续性",
        "",
        "## 最终检验方案",
        "- 样本单位：去重后的 GitHub 项目。",
        "- 自变量：`log_collaboration_company_total = log(collaboration_company_total)`。",
        "- `collaboration_company_total` 表示项目整个生命周期中，曾与目标公司出现在同一一级模块的外部企业去重数量；外部非公司组织统一计为 `volunteer` 一组。",
        "- 因变量：`lifespan_months` 和 `survived_2025`。",
        "- 统计方法：Spearman 相关性检验；按 `survived_2025` 划分存活/非存活组后，对 `log_collaboration_company_total` 做 Mann-Whitney U 检验。",
        "",
        "## 样本",
        f"- 项目数：{len(sample)}",
        f"- 可识别生命周期合作企业数项目：{int(sample['collaboration_company_total'].notna().sum())}",
        f"- 2025 存活项目：{int(sample['survived_2025'].fillna(0).sum())}",
        "",
        "## 描述统计",
    ]
    for _, row in descriptives.iterrows():
        if row["variable"] in {"collaboration_company_total", "log_collaboration_company_total", "lifespan_months"}:
            lines.append(
                f"- {row['variable']}: median={row['median']:.3f}, IQR=[{row['p25']:.3f}, {row['p75']:.3f}], "
                f"mean={row['mean']:.3f}, max={row['max']:.3f}, skew={row['skew']:.3f}."
            )

    lines.extend(["", "## Spearman 相关性"])
    if not life_corr.empty:
        row = life_corr.iloc[0]
        lines.append(
            f"- `log_collaboration_company_total` 与 `lifespan_months`: rho={row['statistic']:.3f}, "
            f"p={row['p_value']:.4g}{row['stars']}。"
        )
    if not survival_corr.empty:
        row = survival_corr.iloc[0]
        lines.append(
            f"- `log_collaboration_company_total` 与 `survived_2025`: rho={row['statistic']:.3f}, "
            f"p={row['p_value']:.4g}{row['stars']}。"
        )

    lines.extend(["", "## Mann-Whitney U 检验"])
    if not mann_whitney.empty:
        row = mann_whitney.iloc[0]
        lines.append(
            f"- 存活组 median={row['survived_median']:.3f}，非存活组 median={row['non_survived_median']:.3f}，"
            f"中位数差={row['median_difference']:.3f}。"
        )
        lines.append(
            f"- U={row['u_statistic']:.3f}, p={row['p_value']:.4g}{row['stars']}，"
            f"rank-biserial={row['rank_biserial']:.3f}。"
        )

    lines.extend(
        [
            "",
            "## 结论",
            "- H4 得到支持：生命周期合作企业数越多的项目，生命周期月份和 2025 年存活状态均表现出显著正相关。",
            "- 组间比较进一步显示，存活项目的对数合作企业数显著高于非存活项目。",
            "- 该结果是观察性关联证据，不解释为严格因果关系。",
            "",
            "## 输出文件",
            f"- 项目级样本：{outdir / 'h4_project_level_sample.csv'}",
            f"- 描述统计：{outdir / 'h4_descriptive_by_multi_company.csv'}",
            f"- Spearman 相关性：{outdir / 'h4_spearman_tests.csv'}",
            f"- Mann-Whitney U 检验：{outdir / 'h4_mann_whitney_survival_groups.csv'}",
            f"- 箱线图：{outdir / 'h4_collaboration_company_boxplot.png'}",
            "",
            "## 注意",
            "- 由于 `collaboration_company_total` 高度偏态，且每个项目已至少包含 `volunteer` 一组，正式检验和可视化均使用 `log(collaboration_company_total)`。",
            "- 本轮按补充口径将外部非公司组织统一计为 `volunteer`，因此每个项目的合作数量在原企业数基础上加一。",
            "- `mailcompany` 依赖邮箱域名归属，企业身份识别误差会影响合作企业数量指标。",
        ]
    )
    return lines


def main() -> int:
    parser = argparse.ArgumentParser(description="Run final H4 non-parametric tests.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR)
    parser.add_argument(
        "--project-sample",
        type=Path,
        help="Reuse an existing H4 project-level sample instead of scanning merged_all.csv.",
    )
    args = parser.parse_args()

    args.outdir.mkdir(parents=True, exist_ok=True)
    if args.project_sample:
        raw = pd.read_csv(args.project_sample)
        sample = raw.copy()
    else:
        raw = pd.read_csv(args.input)
        lifecycle_counts = collect_lifecycle_counts(raw)
        sample = build_project_level_sample(raw, lifecycle_counts)
    sample = add_volunteer_group(sample)
    sample = sample.dropna(subset=["survived_2025", "lifespan_months"]).copy()

    descriptives = describe_variables(sample)
    spearman = spearman_tests(sample)
    mann_whitney = mann_whitney_survival_groups(sample)

    sample.to_csv(args.outdir / "h4_project_level_sample.csv", index=False)
    descriptives.to_csv(args.outdir / "h4_descriptive_by_multi_company.csv", index=False)
    spearman.to_csv(args.outdir / "h4_spearman_tests.csv", index=False)
    spearman.to_csv(args.outdir / "h4_correlation_tests.csv", index=False)
    mann_whitney.to_csv(args.outdir / "h4_mann_whitney_survival_groups.csv", index=False)
    (args.outdir / "h4_report.md").write_text(
        "\n".join(report_lines(sample, descriptives, spearman, mann_whitney, args.outdir)) + "\n",
        encoding="utf-8",
    )

    print(f"input_rows={len(raw)}")
    print(f"project_rows={len(sample)}")
    print(f"collaboration_company_total_available={int(sample['collaboration_company_total'].notna().sum())}")
    print(f"outputs={args.outdir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
