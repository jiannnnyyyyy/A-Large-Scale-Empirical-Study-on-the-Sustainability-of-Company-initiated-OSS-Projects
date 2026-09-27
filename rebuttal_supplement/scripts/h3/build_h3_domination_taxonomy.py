#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Build the final H2/3 project-age-year dominance taxonomy.

Current H2/3 definition:
- A 12-month project-age window is treated as one comparable observation period.
- company_dominant_1y is recomputed by aggregating all commits in that year and
  applying the CA dominance rule to module-level company shares.
- The final taxonomy is based on yearly target-company dominance, not monthly
  dominance counts or natural calendar years.
"""

from __future__ import annotations

import argparse
import csv
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

try:
    import scipy.stats as stats
except Exception:  # pragma: no cover
    stats = None


PROJECT_ROOT = Path("<PROJECT_ROOT>")
BASE_DIR = PROJECT_ROOT / "analyse1/H2/3"
PROJECT_TABLE = PROJECT_ROOT / "analyse1/H2/2/h2_project_table.csv"
DATA_ROOT = PROJECT_ROOT / "data"
WINDOW_MONTHS = 12
EARLY_STAGE_YEARS = 2
MIN_PROJECT_START_KEY = 2008 * 12

REUSABLE_1Y_COLS = {"company_dominant_1y", "commit_total_1y", "company_commit_total_1y", "active_year_1y"}

PROJECT_META_COLS = [
    "repo_url",
    "company_name",
    "repo_full_name",
    "repo_slug",
    "org_name",
    "metrics_path",
    "creation_ym",
    "last_commit_ym",
    "death_ym",
    "creation_year",
    "category",
    "category_label",
    "status_in_2025",
    "survived_2025",
    "log_stargazers",
    "log_forks",
    "log_contributors",
    "log_commits",
]

OTHER_CATEGORY = "non_dominant"

FINAL_CATEGORIES = [
    "early_incubation",
    "full_time_hosting_dependency",
    "growing_domination",
    "occasional_domination",
    "last_remaining",
    OTHER_CATEGORY,
]

CATEGORY_DISPLAY_NAMES = {
    "early_incubation": "early incubation",
    "full_time_hosting_dependency": "full-time hosting",
    "growing_domination": "growing domination",
    "occasional_domination": "occasional domination",
    "last_remaining": "last remaining",
    OTHER_CATEGORY: "non-dominant / no company dominance",
}

SENSITIVITY_WEIGHTS: dict[str, dict[str, float]] = {
    "baseline": {
        "external_retention": 0.35,
        "external_contributor_strength": 0.25,
        "active_months_share": 0.20,
        "external_commit_space": 0.20,
    },
    "equal_weights": {
        "external_retention": 0.25,
        "external_contributor_strength": 0.25,
        "active_months_share": 0.25,
        "external_commit_space": 0.25,
    },
    "retention_heavy": {
        "external_retention": 0.50,
        "external_contributor_strength": 0.20,
        "active_months_share": 0.15,
        "external_commit_space": 0.15,
    },
    "contributors_heavy": {
        "external_retention": 0.20,
        "external_contributor_strength": 0.50,
        "active_months_share": 0.15,
        "external_commit_space": 0.15,
    },
    "activity_heavy": {
        "external_retention": 0.20,
        "external_contributor_strength": 0.20,
        "active_months_share": 0.40,
        "external_commit_space": 0.20,
    },
    "external_commit_space_heavy": {
        "external_retention": 0.20,
        "external_contributor_strength": 0.20,
        "active_months_share": 0.20,
        "external_commit_space": 0.40,
    },
}

MONTH_LOOKUP = {
    "Jan": 1,
    "Feb": 2,
    "Mar": 3,
    "Apr": 4,
    "May": 5,
    "Jun": 6,
    "Jul": 7,
    "Aug": 8,
    "Sep": 9,
    "Oct": 10,
    "Nov": 11,
    "Dec": 12,
}
NON_COMPANY_MARKERS = {
    "",
    "nan",
    "none",
    "null",
    "unknown",
    "individual",
    "personal",
    "independent",
    "na",
    "n/a",
    "-",
}


def clean_cell(x: Any) -> str:
    if x is None:
        return ""
    return str(x).strip()


def norm_company(x: Any) -> str:
    if pd.isna(x):
        return ""
    s = str(x).strip().lower()
    return "" if s in NON_COMPANY_MARKERS else s


def parse_author_month_key(value: str) -> int | None:
    parts = clean_cell(value).split()
    if len(parts) < 6:
        return None
    month = MONTH_LOOKUP.get(parts[1])
    if month is None:
        return None
    try:
        year = int(parts[-1])
    except ValueError:
        return None
    return year * 12 + month - 1


def ym_to_key(value: Any) -> int | None:
    s = clean_cell(value)
    if not s:
        return None
    try:
        period = pd.Period(s, freq="M")
    except Exception:
        return None
    return period.year * 12 + period.month - 1


def project_ym_to_key(value: Any) -> int | None:
    s = clean_cell(value)
    if not s:
        return None
    mon_year = re.fullmatch(r"([A-Za-z]{3})-(\d{2}|\d{4})", s)
    if mon_year:
        month = MONTH_LOOKUP.get(mon_year.group(1).title())
        if month is None:
            return None
        year_value = int(mon_year.group(2))
        if year_value < 100:
            year_value = 2000 + year_value if year_value <= 68 else 1900 + year_value
        return year_value * 12 + month - 1
    try:
        period = pd.Period(pd.to_datetime(s, errors="raise"), freq="M")
    except Exception:
        try:
            period = pd.Period(s, freq="M")
        except Exception:
            return None
    return period.year * 12 + period.month - 1


def first_module(path_value: str) -> str:
    if pd.isna(path_value):
        return "/"
    s = str(path_value).strip().replace("\\", "/")
    if not s:
        return "/"
    if s.startswith("/"):
        s = s[1:]
    if "/" not in s:
        return "/"
    module = s.split("/", 1)[0].strip()
    return module if module else "/"


def normalize_identity(value: str) -> str:
    return clean_cell(value).lower()


def read_bot_identities(project_dir: Path) -> tuple[set[str], set[str]]:
    bot_names: set[str] = set()
    bot_emails: set[str] = set()
    bots_path = project_dir / "bots.txt"
    if not bots_path.exists():
        return bot_names, bot_emails
    pattern = re.compile(r"Bot Author Detected:\s*(.*?)\s*<([^>]*)>,\s*Type:\s*(\d+)")
    with bots_path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            match = pattern.search(line)
            if not match:
                continue
            name, email, _kind = match.groups()
            if name:
                bot_names.add(normalize_identity(name))
            if email:
                bot_emails.add(normalize_identity(email))
    return bot_names, bot_emails


def safe_div(num: float, den: float) -> float:
    return float(num) / float(den) if den else 0.0


def safe_float(row: pd.Series, key: str, default: float = 0.0) -> float:
    value = row.get(key, default)
    try:
        value = float(value)
    except Exception:
        return default
    return value if math.isfinite(value) else default


def safe_int(row: pd.Series, key: str, default: int = 0) -> int:
    return int(round(safe_float(row, key, float(default))))


def display_category(category: str) -> str:
    display = CATEGORY_DISPLAY_NAMES.get(category)
    return f"{category} ({display})" if display else category


def new_period_bucket() -> dict[str, Any]:
    return {
        "all_revs": set(),
        "all_months": set(),
        "target_revs": set(),
        "all_devs_nonbot": set(),
        "target_devs_nonbot": set(),
        "external_devs_nonbot": set(),
        "external_months_by_dev": defaultdict(set),
        "module_company_revs": defaultdict(lambda: defaultdict(set)),
        "all_modules": set(),
        "target_modules": set(),
    }


def company_dominant_from_modules(module_company_revs: dict, target_company: str) -> int:
    for comp_revs in module_company_revs.values():
        if not comp_revs:
            continue
        total_revs = set()
        for revs in comp_revs.values():
            total_revs.update(revs)
        total = len(total_revs)
        if total <= 0:
            continue
        comp_counts = sorted(
            ((company, len(revs)) for company, revs in comp_revs.items()),
            key=lambda item: item[1],
            reverse=True,
        )
        if not comp_counts:
            continue
        top_company, top_count = comp_counts[0]
        ca1 = top_count / total
        ca2 = comp_counts[1][1] / total if len(comp_counts) > 1 else 0.0
        dominance = 0.5 * (1.0 - (ca1**2 - ca2**2))
        if ca1**2 > dominance and top_company == target_company:
            return 1
    return 0


def project_dir_from_metrics_path(metrics_path: Any) -> Path | None:
    s = clean_cell(metrics_path)
    if not s:
        return None
    path = Path(s)
    if path.name == "company_monthly_metrics.csv":
        return path.parent
    return path


def load_project_table() -> pd.DataFrame:
    raw = pd.read_csv(PROJECT_TABLE)
    keep = [col for col in PROJECT_META_COLS if col in raw.columns]
    return raw[keep].drop_duplicates("repo_url")


def key_to_ym(month_key: int) -> str:
    year = month_key // 12
    month = month_key % 12 + 1
    return f"{year:04d}-{month:02d}"


def missing_project_rows(panel: pd.DataFrame, projects: pd.DataFrame) -> pd.DataFrame:
    panel_repos = set(panel["repo_url"].dropna().astype(str)) if "repo_url" in panel.columns else set()
    return projects[~projects["repo_url"].astype(str).isin(panel_repos)].copy()


def build_project_year_skeleton(projects: pd.DataFrame) -> pd.DataFrame:
    meta_cols = [
        "company_name",
        "repo_full_name",
        "repo_url",
        "repo_slug",
        "status_in_2025",
        "survived_2025",
        "category",
        "category_label",
        "metrics_path",
    ]
    rows: list[dict[str, Any]] = []
    for row in projects.itertuples(index=False):
        row_dict = row._asdict()
        start_key = project_ym_to_key(row_dict.get("creation_ym"))
        end_key = project_ym_to_key(row_dict.get("last_commit_ym"))
        if end_key is None:
            end_key = project_ym_to_key(row_dict.get("death_ym"))
        if start_key is None or end_key is None:
            continue
        start_key = max(start_key, MIN_PROJECT_START_KEY)
        if end_key < start_key:
            end_key = start_key
        n_years = int((end_key - start_key) // WINDOW_MONTHS + 1)
        meta = {col: row_dict.get(col, "") for col in meta_cols if col in row_dict}
        for period_index in range(1, n_years + 1):
            period_start = start_key + (period_index - 1) * WINDOW_MONTHS
            period_end = min(period_start + WINDOW_MONTHS - 1, end_key)
            out = dict(meta)
            out.update(
                {
                    "period_index": period_index,
                    "period_start": key_to_ym(period_start),
                    "period_end": key_to_ym(period_end),
                }
            )
            rows.append(out)
    return pd.DataFrame(rows)


def build_year_skeleton(base_panel: pd.DataFrame, projects: pd.DataFrame) -> pd.DataFrame:
    panel = base_panel.copy()
    if "metrics_path" not in panel.columns:
        panel = panel.merge(projects[["repo_url", "metrics_path"]], on="repo_url", how="left")

    required = {"period_start", "period_end", "repo_url", "company_name", "metrics_path"}
    missing = required - set(panel.columns)
    if missing:
        raise ValueError(f"panel is missing required columns: {sorted(missing)}")

    meta_cols = [
        "company_name",
        "repo_full_name",
        "repo_url",
        "repo_slug",
        "status_in_2025",
        "survived_2025",
        "category",
        "category_label",
        "metrics_path",
    ]
    rows: list[dict[str, Any]] = []
    for (repo_url, company_name, metrics_path), gdf in panel.groupby(
        ["repo_url", "company_name", "metrics_path"], dropna=False
    ):
        starts = [ym_to_key(v) for v in gdf["period_start"]]
        ends = [ym_to_key(v) for v in gdf["period_end"]]
        starts = [v for v in starts if v is not None]
        ends = [v for v in ends if v is not None]
        if not starts or not ends:
            continue
        min_key = min(starts)
        max_key = max(ends)
        n_years = int((max_key - min_key) // WINDOW_MONTHS + 1)
        meta = {
            col: gdf[col].iloc[0]
            for col in meta_cols
            if col in gdf.columns
        }
        for period_index in range(1, n_years + 1):
            start_key = min_key + (period_index - 1) * WINDOW_MONTHS
            end_key = min(start_key + WINDOW_MONTHS - 1, max_key)
            row = dict(meta)
            row.update(
                {
                    "period_index": period_index,
                    "period_start": key_to_ym(start_key),
                    "period_end": key_to_ym(end_key),
                }
            )
            rows.append(row)
    return pd.DataFrame(rows)


def build_version_panel(base_panel: pd.DataFrame, projects: pd.DataFrame) -> pd.DataFrame:
    base_panel = build_year_skeleton(base_panel, projects)
    panel = base_panel.copy()

    required = {"period_start", "period_end", "repo_url", "company_name", "metrics_path"}
    missing = required - set(panel.columns)
    if missing:
        raise ValueError(f"panel is missing required columns: {sorted(missing)}")

    rows: list[dict[str, Any]] = []
    for (repo_url, company_name, metrics_path), gdf in panel.groupby(
        ["repo_url", "company_name", "metrics_path"], dropna=False
    ):
        target_company = norm_company(company_name)
        project_dir = project_dir_from_metrics_path(metrics_path)
        buckets_by_period: dict[int, dict[str, Any]] = defaultdict(new_period_bucket)
        read_error = ""

        if project_dir is None:
            read_error = "missing metrics_path"
        else:
            merged_path = project_dir / "merged_all.csv"
            if not merged_path.exists():
                read_error = f"missing merged_all.csv: {merged_path}"
            else:
                windows = {
                    int(row.period_index): (
                        ym_to_key(row.period_start),
                        ym_to_key(row.period_end),
                    )
                    for row in gdf.itertuples(index=False)
                }
                min_key = min(start for start, _end in windows.values() if start is not None)
                max_key = max(end for _start, end in windows.values() if end is not None)
                try:
                    usecols = [
                        "rev",
                        "author_name",
                        "author_email",
                        "author_date",
                        "UserID",
                        "mailcompany",
                        "file_path",
                    ]
                    df = pd.read_csv(
                        merged_path,
                        usecols=lambda col: col in usecols,
                        dtype=str,
                        encoding="utf-8",
                        encoding_errors="replace",
                        low_memory=False,
                    )
                    required_cols = {"rev", "author_date", "mailcompany", "file_path"}
                    miss = required_cols - set(df.columns)
                    if miss:
                        read_error = f"missing columns: {sorted(miss)}"
                    elif not df.empty:
                        month_parts = df["author_date"].fillna("").str.split()
                        df["_month"] = month_parts.str[1].map(MONTH_LOOKUP)
                        df["_year"] = pd.to_numeric(month_parts.str[-1], errors="coerce")
                        df["_month_key"] = df["_year"] * 12 + df["_month"] - 1
                        df = df[
                            df["_month_key"].notna()
                            & (df["_month_key"] >= min_key)
                            & (df["_month_key"] <= max_key)
                        ].copy()
                        if not df.empty:
                            df["_month_key"] = df["_month_key"].astype(int)
                            df["_period_index"] = ((df["_month_key"] - min_key) // WINDOW_MONTHS + 1).astype(int)
                            df = df[df["_period_index"].isin(windows)].copy()

                        if not df.empty:
                            bot_names, bot_emails = read_bot_identities(project_dir)
                            for col in ["UserID", "author_email", "author_name", "mailcompany", "file_path"]:
                                if col not in df.columns:
                                    df[col] = ""
                            df["rev"] = df["rev"].fillna("").astype(str).str.strip()
                            df = df[df["rev"] != ""].copy()
                            df["_company"] = df["mailcompany"].map(norm_company)
                            df["_module"] = df["file_path"].map(first_module)
                            df["_dev_id"] = (
                                df["UserID"].fillna("").astype(str).str.strip()
                                .mask(lambda s: s == "", df["author_email"].fillna("").astype(str).str.strip())
                                .mask(lambda s: s == "", df["author_name"].fillna("").astype(str).str.strip())
                            )
                            norm_email = df["author_email"].fillna("").astype(str).str.lower().str.strip()
                            norm_name = df["author_name"].fillna("").astype(str).str.lower().str.strip()
                            df["_is_bot"] = (
                                norm_email.isin(bot_emails)
                                | norm_name.isin(bot_names)
                                | norm_name.str.contains(r"\[bot\]", regex=True, na=False)
                                | norm_email.str.contains("bot", regex=False, na=False)
                            )

                            for period_index, pdf in df.groupby("_period_index", sort=False):
                                bucket = buckets_by_period[int(period_index)]
                                bucket["all_revs"].update(pdf["rev"].unique())
                                bucket["all_months"].update(pdf["_month_key"].astype(int).unique())
                                bucket["all_modules"].update(pdf["_module"].dropna().unique())

                                nonbot = pdf[(pdf["_dev_id"] != "") & (~pdf["_is_bot"])]
                                bucket["all_devs_nonbot"].update(nonbot["_dev_id"].unique())

                                target = pdf[pdf["_company"] == target_company]
                                bucket["target_revs"].update(target["rev"].unique())
                                bucket["target_modules"].update(target["_module"].dropna().unique())
                                target_nonbot = target[(target["_dev_id"] != "") & (~target["_is_bot"])]
                                bucket["target_devs_nonbot"].update(target_nonbot["_dev_id"].unique())

                                external_nonbot = pdf[
                                    (pdf["_company"] != target_company)
                                    & (pdf["_dev_id"] != "")
                                    & (~pdf["_is_bot"])
                                ]
                                bucket["external_devs_nonbot"].update(external_nonbot["_dev_id"].unique())
                                for dev, months in external_nonbot.groupby("_dev_id")["_month_key"]:
                                    bucket["external_months_by_dev"][dev].update(months.astype(int).tolist())

                                company_pdf = pdf[pdf["_company"] != ""]
                                if not company_pdf.empty:
                                    dedup = company_pdf[["rev", "_module", "_company"]].drop_duplicates()
                                    for (module, company), revs in dedup.groupby(["_module", "_company"])["rev"]:
                                        bucket["module_company_revs"][module][company].update(revs.unique())
                except Exception as exc:
                    read_error = f"{type(exc).__name__}: {exc}"

        for row in gdf.sort_values("period_index").itertuples(index=False):
            out = row._asdict()
            period_index = int(out["period_index"])
            bucket = buckets_by_period.get(period_index, new_period_bucket())
            all_revs = bucket["all_revs"]
            target_revs = bucket["target_revs"]
            all_devs = bucket["all_devs_nonbot"]
            target_devs = bucket["target_devs_nonbot"]
            external_devs = bucket["external_devs_nonbot"]
            retained_external = sum(1 for months in bucket["external_months_by_dev"].values() if len(months) >= 2)

            out["active_months_1y"] = int(len(bucket["all_months"]))
            out["commit_total_1y"] = int(len(all_revs))
            out["company_commit_total_1y"] = int(len(target_revs))
            out["company_dominant_1y"] = int(
                company_dominant_from_modules(bucket["module_company_revs"], target_company)
            )
            out["company_commit_share_total_1y"] = safe_div(len(target_revs), len(all_revs))
            out["company_developer_share_total_1y"] = safe_div(len(target_devs), len(all_devs))
            out["external_contributors_1y"] = int(len(external_devs))
            out["external_retention_1y"] = safe_div(retained_external, len(external_devs))
            out["breadth_modules_company_1y"] = safe_div(
                len(bucket["target_modules"]),
                len(bucket["all_modules"]),
            )
            out["active_year_1y"] = int(len(all_revs) > 0)
            out["raw_read_error"] = read_error
            rows.append(out)

    return pd.DataFrame(rows)


def p90_positive(series: pd.Series) -> float:
    vals = pd.to_numeric(series, errors="coerce").fillna(0)
    positive = vals[vals > 0]
    if positive.empty:
        return 1.0
    p90 = float(positive.quantile(0.90))
    return p90 if math.isfinite(p90) and p90 > 0 else 1.0


def add_score_components(panel: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    out = panel.copy()
    p90 = p90_positive(out["external_contributors_1y"])
    out["external_contributor_strength"] = (
        np.log1p(pd.to_numeric(out["external_contributors_1y"], errors="coerce").fillna(0)) / math.log1p(p90)
    ).clip(upper=1.0)
    out["active_months_share"] = (
        pd.to_numeric(out["active_months_1y"], errors="coerce").fillna(0).clip(upper=WINDOW_MONTHS) / WINDOW_MONTHS
    )
    out["external_retention_component"] = pd.to_numeric(
        out["external_retention_1y"], errors="coerce"
    ).fillna(0).clip(0, 1)
    company_share = pd.to_numeric(out["company_commit_share_total_1y"], errors="coerce").fillna(0).clip(0, 1)
    out["external_commit_space"] = 1.0 - company_share
    return out, p90


def compute_handover_scores(panel: pd.DataFrame) -> pd.DataFrame:
    out, _p90 = add_score_components(panel)
    for name, weights in SENSITIVITY_WEIGHTS.items():
        out[f"community_handover_score_{name}"] = (
            weights["external_retention"] * out["external_retention_component"]
            + weights["external_contributor_strength"] * out["external_contributor_strength"]
            + weights["active_months_share"] * out["active_months_share"]
            + weights["external_commit_space"] * out["external_commit_space"]
        ).clip(0, 1)
    return out


def linear_slope(values: pd.Series) -> float:
    vals = pd.to_numeric(values, errors="coerce").dropna().to_numpy(dtype=float)
    if len(vals) < 2:
        return 0.0
    x = np.arange(len(vals), dtype=float)
    return float(np.polyfit(x, vals, 1)[0])


def max_run(flags: list[bool]) -> int:
    best = 0
    cur = 0
    for flag in flags:
        if flag:
            cur += 1
            best = max(best, cur)
        else:
            cur = 0
    return best


def final_run(flags: list[bool]) -> int:
    count = 0
    for flag in reversed(flags):
        if flag:
            count += 1
        else:
            break
    return count


def count_transitions(flags: list[int]) -> int:
    if len(flags) < 2:
        return 0
    return int(sum(1 for a, b in zip(flags, flags[1:]) if int(a) != int(b)))


def mean_head_tail(gdf: pd.DataFrame, col: str, n: int, tail: bool = False) -> float:
    vals = pd.to_numeric(gdf[col], errors="coerce")
    vals = vals.tail(n) if tail else vals.head(n)
    vals = vals.dropna()
    return float(vals.mean()) if not vals.empty else 0.0


def mean_final_active(gdf: pd.DataFrame, col: str, n: int = 2) -> float:
    active = gdf[pd.to_numeric(gdf["active_year_1y"], errors="coerce").fillna(0) > 0]
    vals = pd.to_numeric(active[col].tail(n), errors="coerce").dropna()
    return float(vals.mean()) if not vals.empty else 0.0


def max_final_active(gdf: pd.DataFrame, col: str, n: int = 2) -> float:
    active = gdf[pd.to_numeric(gdf["active_year_1y"], errors="coerce").fillna(0) > 0]
    vals = pd.to_numeric(active[col].tail(n), errors="coerce").dropna()
    return float(vals.max()) if not vals.empty else 0.0


def all_final_active_dominant(gdf: pd.DataFrame, n: int = 2) -> bool:
    active = gdf[pd.to_numeric(gdf["active_year_1y"], errors="coerce").fillna(0) > 0]
    if len(active) < n:
        return False
    vals = pd.to_numeric(active["company_dominant_1y"].tail(n), errors="coerce").fillna(0)
    return bool((vals == 1).all())


def max_run_in_tail(flags: list[int], n: int) -> int:
    if n <= 0:
        return 0
    return max_run([bool(x) for x in flags[-n:]])


def build_sequence_features(panel: pd.DataFrame, projects: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    score_cols = [f"community_handover_score_{name}" for name in SENSITIVITY_WEIGHTS]

    for repo_url, gdf in panel.sort_values(["repo_url", "period_index"]).groupby("repo_url"):
        gdf = gdf.sort_values("period_index").copy()
        active_gdf = gdf[pd.to_numeric(gdf["active_year_1y"], errors="coerce").fillna(0) > 0].copy()
        if active_gdf.empty:
            active_gdf = gdf.copy()

        flags = pd.to_numeric(gdf["company_dominant_1y"], errors="coerce").fillna(0).astype(int).tolist()
        n_periods = int(len(gdf))
        active_years_total = int(len(active_gdf))
        dominant_years_total = int(sum(flags))
        dominance_year_share = safe_div(dominant_years_total, n_periods)
        first_dom = next((idx + 1 for idx, flag in enumerate(flags) if flag), np.nan)
        last_dom = next((len(flags) - idx for idx, flag in enumerate(reversed(flags)) if flag), np.nan)
        max_dom_run = max_run([bool(x) for x in flags])
        final_dom_run = final_run([bool(x) for x in flags])
        transitions = count_transitions(flags)
        half_point = max(1, math.ceil(n_periods / 2))
        late_half_n = max(0, n_periods - half_point)

        row: dict[str, Any] = {
            "repo_url": repo_url,
            "n_periods": n_periods,
            "observed_years_total": n_periods,
            "active_years_total": active_years_total,
            "company_dominance_any": int(dominant_years_total > 0),
            "dominance_sequence": " -> ".join(str(x) for x in flags),
            "dominant_years_total": dominant_years_total,
            "dominance_year_share": dominance_year_share,
            "first_dominant_year": first_dom,
            "last_dominant_year": last_dom,
            "max_dominant_run_years": max_dom_run,
            "final_dominant_run_years": final_dom_run,
            "dominance_transitions": transitions,
            "early2_company_commit_share_mean": mean_head_tail(gdf, "company_commit_share_total_1y", EARLY_STAGE_YEARS),
            "late2_company_commit_share_mean": mean_head_tail(gdf, "company_commit_share_total_1y", EARLY_STAGE_YEARS, tail=True),
            "early_half_company_commit_share_mean": mean_head_tail(gdf, "company_commit_share_total_1y", half_point),
            "late_half_company_commit_share_mean": mean_head_tail(gdf, "company_commit_share_total_1y", late_half_n, tail=True),
            "late_half_max_dominant_run_years": max_run_in_tail(flags, late_half_n),
            "company_commit_share_slope": linear_slope(gdf["company_commit_share_total_1y"]),
            "external_contributors_mean": float(
                pd.to_numeric(active_gdf["external_contributors_1y"], errors="coerce").fillna(0).mean()
            ),
            "final2_external_contributors_mean": mean_final_active(active_gdf, "external_contributors_1y", 2),
            "final2_external_retention_mean": mean_final_active(active_gdf, "external_retention_1y", 2),
            "final2_commit_total_mean": mean_head_tail(gdf, "commit_total_1y", 2, tail=True),
            "final2_commit_total_max": float(pd.to_numeric(gdf["commit_total_1y"].tail(2), errors="coerce").fillna(0).max()),
            "final2_company_dominant_all": bool(len(flags) >= 2 and all(int(x) == 1 for x in flags[-2:])),
            "total_active_months_in_panel": float(pd.to_numeric(gdf["active_months_1y"], errors="coerce").fillna(0).sum()),
        }
        for col in score_cols:
            vals = pd.to_numeric(active_gdf[col], errors="coerce").dropna()
            row[f"{col}_mean"] = float(vals.mean()) if not vals.empty else np.nan
            row[f"{col}_final2_mean"] = mean_final_active(active_gdf, col, 2)
        rows.append(row)

    seq = pd.DataFrame(rows)
    meta_cols = [
        "repo_url",
        "company_name",
        "repo_full_name",
        "repo_slug",
        "status_in_2025",
        "survived_2025",
        "category",
        "category_label",
        "org_name",
        "creation_year",
        "log_stargazers",
        "log_forks",
        "log_contributors",
        "log_commits",
    ]
    meta = projects[[col for col in meta_cols if col in projects.columns]].drop_duplicates("repo_url")
    return seq.merge(meta, on="repo_url", how="left")


def ecosystem_cutoffs(seq: pd.DataFrame) -> dict[str, float]:
    cutoffs: dict[str, float] = {}
    for name in SENSITIVITY_WEIGHTS:
        col = f"community_handover_score_{name}_final2_mean"
        vals = pd.to_numeric(seq[col], errors="coerce").dropna()
        cutoffs[name] = float(vals.median()) if not vals.empty else np.nan
    return cutoffs


def classify_final_pattern(
    row: pd.Series,
    score_scheme: str,
    cutoffs: dict[str, float],
    early_stage_years: int = EARLY_STAGE_YEARS,
    last_n: int = 2,
    low_commit_threshold: float = 20,
    long_run_threshold: int = 3,
    growing_run_threshold: int = 2,
) -> tuple[str, str]:
    active_years = safe_int(row, "observed_years_total", safe_int(row, "active_years_total"))
    dominant_years = safe_int(row, "dominant_years_total")
    first_dom = safe_float(row, "first_dominant_year", np.nan)
    last_dom = safe_float(row, "last_dominant_year", np.nan)
    max_run_years = safe_int(row, "max_dominant_run_years")
    final_commit_max = safe_float(row, "final2_commit_total_max")
    late_half_run = safe_int(row, "late_half_max_dominant_run_years")

    if active_years <= 0 or dominant_years <= 0:
        return OTHER_CATEGORY, "No company-dominant project-age years are available."

    if (
        first_dom == first_dom
        and first_dom >= active_years - last_n + 1
        and final_commit_max < low_commit_threshold
    ):
        return (
            "last_remaining",
            "Dominance first appears in the final two project-age years under very low final-stage activity.",
        )

    early_incubation = (
        first_dom == first_dom
        and last_dom == last_dom
        and first_dom <= early_stage_years
        and last_dom <= early_stage_years
    )
    if early_incubation:
        return (
            "early_incubation",
            "Dominance occurs only in the first two project-age years and then recedes.",
        )

    if (
        first_dom == first_dom
        and first_dom > early_stage_years
        and dominant_years >= growing_run_threshold
        and late_half_run >= growing_run_threshold
    ):
        return (
            "growing_domination",
            "The company is not dominant in the first two years but becomes persistently dominant later.",
        )

    if max_run_years >= long_run_threshold:
        return (
            "full_time_hosting_dependency",
            "The company keeps at least three consecutive dominant project-age years.",
        )

    return (
        "occasional_domination",
        "Dominance exists but is brief, scattered, or does not satisfy the more specific yearly patterns.",
    )


def add_final_patterns(seq: pd.DataFrame) -> pd.DataFrame:
    out = seq.copy()
    cutoffs = ecosystem_cutoffs(out)
    for name in SENSITIVITY_WEIGHTS:
        classified = out.apply(
            lambda row, scheme=name: classify_final_pattern(row, scheme, cutoffs),
            axis=1,
        )
        out[f"dominance_pattern_final_{name}"] = [item[0] for item in classified]
        out[f"pattern_reason_final_{name}"] = [item[1] for item in classified]
    out["dominance_pattern_final"] = out["dominance_pattern_final_baseline"]
    out["pattern_reason_final"] = out["pattern_reason_final_baseline"]
    return out


def distribution(df: pd.DataFrame, category_col: str, include_other: bool = True) -> pd.DataFrame:
    work = df.copy()
    if not include_other:
        work = work[work[category_col] != OTHER_CATEGORY].copy()
    out = (
        work.groupby(["status_in_2025", category_col], dropna=False)
        .size()
        .reset_index(name="project_count")
        .rename(columns={category_col: "dominance_pattern_final"})
    )
    out["percent_within_status"] = out["project_count"] / out.groupby("status_in_2025")[
        "project_count"
    ].transform("sum")
    return out.sort_values(["status_in_2025", "project_count"], ascending=[True, False])


def sensitivity_summary(seq: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    cutoffs = ecosystem_cutoffs(seq)
    baseline_col = "community_handover_score_baseline_final2_mean"
    baseline_high = pd.to_numeric(seq[baseline_col], errors="coerce") >= cutoffs["baseline"]
    baseline_pattern = seq["dominance_pattern_final_baseline"]
    rows: list[dict[str, Any]] = []
    project_rows: list[pd.DataFrame] = []

    for name, cutoff in cutoffs.items():
        col = f"community_handover_score_{name}_final2_mean"
        high = pd.to_numeric(seq[col], errors="coerce") >= cutoff
        pattern_col = f"dominance_pattern_final_{name}"
        tmp = seq[["repo_url", "status_in_2025", "survived_2025", pattern_col, col]].copy()
        tmp = tmp.rename(columns={col: "score", pattern_col: "dominance_pattern_final"})
        tmp["scheme"] = name
        tmp["high_handover"] = high
        tmp["cutoff_median"] = cutoff
        project_rows.append(tmp)

        active_rate_high = seq.loc[high, "survived_2025"].mean() if high.any() else np.nan
        active_rate_low = seq.loc[~high, "survived_2025"].mean() if (~high).any() else np.nan
        high_agreement = float((high == baseline_high).mean()) if name != "baseline" else 1.0
        pattern_agreement = float((seq[pattern_col] == baseline_pattern).mean()) if name != "baseline" else 1.0
        rho = np.nan
        p_value = np.nan
        if stats is not None and pd.to_numeric(seq[col], errors="coerce").nunique(dropna=True) > 1:
            rho, p_value = stats.spearmanr(
                pd.to_numeric(seq[col], errors="coerce"),
                seq["survived_2025"],
                nan_policy="omit",
            )
        rows.append(
            {
                "scheme": name,
                "cutoff_median": cutoff,
                "high_handover_projects": int(high.sum()),
                "low_handover_projects": int((~high).sum()),
                "survival_rate_high_handover": float(active_rate_high) if pd.notna(active_rate_high) else np.nan,
                "survival_rate_low_handover": float(active_rate_low) if pd.notna(active_rate_low) else np.nan,
                "difference_high_minus_low": (
                    float(active_rate_high - active_rate_low)
                    if pd.notna(active_rate_high) and pd.notna(active_rate_low)
                    else np.nan
                ),
                "agreement_with_baseline_high_label": high_agreement,
                "agreement_with_baseline_pattern": pattern_agreement,
                "spearman_rho_score_survival": float(rho) if pd.notna(rho) else np.nan,
                "spearman_p_value": float(p_value) if pd.notna(p_value) else np.nan,
            }
        )
    return pd.DataFrame(rows), pd.concat(project_rows, ignore_index=True)


def threshold_sensitivity(seq: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    scenarios = [
        {"scenario": "baseline_rules", "early_years": 2, "long_run": 3, "growing_run": 2, "last_n": 2, "low_commit": 20},
        {"scenario": "early_stage_1_year", "early_years": 1, "long_run": 3, "growing_run": 2, "last_n": 2, "low_commit": 20},
        {"scenario": "early_stage_3_years", "early_years": 3, "long_run": 3, "growing_run": 2, "last_n": 2, "low_commit": 20},
        {"scenario": "long_run_2_years", "early_years": 2, "long_run": 2, "growing_run": 2, "last_n": 2, "low_commit": 20},
        {"scenario": "long_run_4_years", "early_years": 2, "long_run": 4, "growing_run": 2, "last_n": 2, "low_commit": 20},
        {"scenario": "growing_run_1_year", "early_years": 2, "long_run": 3, "growing_run": 1, "last_n": 2, "low_commit": 20},
        {"scenario": "growing_run_3_years", "early_years": 2, "long_run": 3, "growing_run": 3, "last_n": 2, "low_commit": 20},
        {"scenario": "last_1_year", "early_years": 2, "long_run": 3, "growing_run": 2, "last_n": 1, "low_commit": 20},
        {"scenario": "low_commit_10_per_year", "early_years": 2, "long_run": 3, "growing_run": 2, "last_n": 2, "low_commit": 10},
        {"scenario": "low_commit_30_per_year", "early_years": 2, "long_run": 3, "growing_run": 2, "last_n": 2, "low_commit": 30},
    ]
    cutoffs = ecosystem_cutoffs(seq)
    baseline = seq["dominance_pattern_final_baseline"]
    for scenario in scenarios:
        labels = [
            classify_final_pattern(
                row,
                "baseline",
                cutoffs,
                early_stage_years=scenario["early_years"],
                long_run_threshold=scenario["long_run"],
                growing_run_threshold=scenario["growing_run"],
                last_n=scenario["last_n"],
                low_commit_threshold=scenario["low_commit"],
            )[0]
            for _, row in seq.iterrows()
        ]
        tmp = seq.copy()
        tmp["scenario_pattern"] = labels
        for status, gdf in tmp.groupby("status_in_2025"):
            for pattern, count in gdf["scenario_pattern"].value_counts().items():
                rows.append(
                    {
                        "scenario": scenario["scenario"],
                        "status_in_2025": status,
                        "dominance_pattern_final": pattern,
                        "project_count": int(count),
                        "percent_within_status": float(count / len(gdf)),
                        "agreement_with_baseline_pattern": float((pd.Series(labels, index=seq.index) == baseline).mean()),
                    }
                )
    return pd.DataFrame(rows)


def final_external_summary(panel: pd.DataFrame) -> pd.DataFrame:
    variables = [
        "external_contributors_1y",
        "external_retention_1y",
        "community_handover_score_baseline",
        "community_handover_score_equal_weights",
    ]
    rows: list[dict[str, Any]] = []
    for period, gdf in panel.groupby("period_index"):
        if period > 8:
            continue
        for var in variables:
            vals = pd.to_numeric(gdf[var], errors="coerce")
            active = vals[gdf["status_in_2025"] == "Active"].dropna()
            inactive = vals[gdf["status_in_2025"] == "Inactive"].dropna()
            rows.append(
                {
                    "period_index": period,
                    "variable": var,
                    "active_n": int(len(active)),
                    "inactive_n": int(len(inactive)),
                    "active_mean": float(active.mean()) if not active.empty else np.nan,
                    "inactive_mean": float(inactive.mean()) if not inactive.empty else np.nan,
                    "active_median": float(active.median()) if not active.empty else np.nan,
                    "inactive_median": float(inactive.median()) if not inactive.empty else np.nan,
                }
            )
    return pd.DataFrame(rows)


def final_sequence_columns(seq: pd.DataFrame) -> list[str]:
    cols = [
        "repo_url",
        "company_name",
        "repo_full_name",
        "repo_slug",
        "status_in_2025",
        "survived_2025",
        "category",
        "category_label",
        "org_name",
        "creation_year",
        "n_periods",
        "observed_years_total",
        "active_years_total",
        "company_dominance_any",
        "dominance_sequence",
        "dominant_years_total",
        "dominance_year_share",
        "first_dominant_year",
        "last_dominant_year",
        "max_dominant_run_years",
        "final_dominant_run_years",
        "dominance_transitions",
        "early2_company_commit_share_mean",
        "late2_company_commit_share_mean",
        "early_half_company_commit_share_mean",
        "late_half_company_commit_share_mean",
        "late_half_max_dominant_run_years",
        "company_commit_share_slope",
        "external_contributors_mean",
        "final2_external_contributors_mean",
        "final2_external_retention_mean",
        "final2_commit_total_mean",
        "final2_commit_total_max",
        "final2_company_dominant_all",
        "total_active_months_in_panel",
        "community_handover_score_baseline_mean",
        "community_handover_score_baseline_final2_mean",
        "community_handover_score_equal_weights_mean",
        "community_handover_score_equal_weights_final2_mean",
        "community_handover_score_retention_heavy_mean",
        "community_handover_score_retention_heavy_final2_mean",
        "community_handover_score_contributors_heavy_mean",
        "community_handover_score_contributors_heavy_final2_mean",
        "community_handover_score_activity_heavy_mean",
        "community_handover_score_activity_heavy_final2_mean",
        "community_handover_score_external_commit_space_heavy_mean",
        "community_handover_score_external_commit_space_heavy_final2_mean",
        "dominance_pattern_final",
        "pattern_reason_final",
        "dominance_pattern_final_baseline",
        "dominance_pattern_final_equal_weights",
        "dominance_pattern_final_retention_heavy",
        "dominance_pattern_final_contributors_heavy",
        "dominance_pattern_final_activity_heavy",
        "dominance_pattern_final_external_commit_space_heavy",
    ]
    return [col for col in cols if col in seq.columns]


def write_report(
    out_path: Path,
    panel: pd.DataFrame,
    seq: pd.DataFrame,
    dist_all: pd.DataFrame,
    dist_core: pd.DataFrame,
    sens: pd.DataFrame,
    thresh_sens: pd.DataFrame,
) -> None:
    lines: list[str] = []
    lines.append("# H2/3 Final Project-Age-Year Taxonomy and Sensitivity Analysis")
    lines.append("")
    lines.append("## Final definition")
    lines.append("- Each observation period is one project-age year: year 1 covers the first 12 months after project creation, year 2 covers months 13-24, and so on.")
    lines.append("- company_dominant_1y is computed by aggregating all commits in the yearly window and applying the CA module dominance rule.")
    lines.append("- dominance_year_share = dominant_years_total / observed_years_total.")
    lines.append("- The final taxonomy splits projects first by CA dominance: non_dominant projects have no company-dominant project-age years; dominant projects are assigned to one of five paper-inspired modes.")
    lines.append("- Early incubation is limited to the first two project-age years.")
    lines.append("- Full-time hosting requires at least three consecutive company-dominant years.")
    lines.append("- Growing domination is checked before full-time hosting: it starts after the first two years and has at least two later dominant years in the later half of the project life.")
    lines.append("- Last remaining marks projects dominated in the final two years under very low final-stage activity.")
    lines.append("- Occasional domination is the residual dominant mode for brief or scattered dominance.")
    lines.append("")
    lines.append("## Final dominance categories")
    for cat in FINAL_CATEGORIES:
        lines.append(f"- {display_category(cat)}")
    lines.append("")
    lines.append("## Classification rule order and thresholds")
    lines.append("- Rules are applied sequentially in the order below; once a project matches one rule, later rules are not evaluated.")
    lines.append("- non_dominant: dominant_years_total = 0.")
    lines.append("- last_remaining: first_dominant_year >= observed_years_total - 1 and final2_commit_total_max < 20 commits/year.")
    lines.append("- early_incubation: first_dominant_year <= 2 and last_dominant_year <= 2.")
    lines.append("- growing_domination: first_dominant_year > 2; dominant_years_total >= 2; late_half_max_dominant_run_years >= 2.")
    lines.append("- full_time_hosting_dependency: max_dominant_run_years >= 3.")
    lines.append("- occasional_domination: any remaining project with at least one company-dominant year.")
    lines.append("")
    lines.append("## Sample")
    lines.append(f"- Projects with sequence features: {len(seq)}")
    lines.append(f"- Project-age-year panel observations: {len(panel)}")
    for status, count in seq["status_in_2025"].value_counts().items():
        lines.append(f"- {status}: {int(count)}")
    lines.append("")
    lines.append("## Pattern distribution across final categories")
    for status in ["Active", "Inactive"]:
        sub = dist_all[dist_all["status_in_2025"] == status]
        lines.append(status + ":")
        for _, row in sub.iterrows():
            lines.append(f"- {display_category(row['dominance_pattern_final'])}: {int(row['project_count'])} ({row['percent_within_status']:.1%})")
    lines.append("")
    lines.append("## Dominant-mode distribution excluding non-dominant")
    for status in ["Active", "Inactive"]:
        sub = dist_core[dist_core["status_in_2025"] == status]
        lines.append(status + ":")
        for _, row in sub.iterrows():
            lines.append(f"- {display_category(row['dominance_pattern_final'])}: {int(row['project_count'])} ({row['percent_within_status']:.1%})")
    lines.append("")
    lines.append("## community_handover_score weight sensitivity")
    lines.append("High handover is defined as score >= the sample median under each weighting scheme.")
    for _, row in sens.iterrows():
        lines.append(
            f"- {row['scheme']}: cutoff={row['cutoff_median']:.3f}, "
            f"high survival={row['survival_rate_high_handover']:.1%}, "
            f"low survival={row['survival_rate_low_handover']:.1%}, "
            f"pattern agreement={row['agreement_with_baseline_pattern']:.1%}, "
            f"rho={row['spearman_rho_score_survival']:.3f}"
        )
    lines.append("")
    lines.append("## Rule-threshold sensitivity")
    base_agreements = (
        thresh_sens.groupby("scenario")["agreement_with_baseline_pattern"].first().sort_values(ascending=False)
    )
    for scenario, agreement in base_agreements.items():
        lines.append(f"- {scenario}: pattern agreement with baseline rules = {agreement:.1%}")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build final H2/3 project-age-year taxonomy outputs.")
    parser.add_argument("--indir", type=Path, default=BASE_DIR)
    default_panel = BASE_DIR / "h2_3_final_age_1y_panel.csv"
    if not default_panel.exists():
        default_panel = BASE_DIR / "h2_3_final_age_6m_panel.csv"
    parser.add_argument("--base-panel", type=Path, default=default_panel)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    base_panel = pd.read_csv(args.base_panel)
    projects = load_project_table()

    if REUSABLE_1Y_COLS.issubset(base_panel.columns):
        version_panel = base_panel.copy()
        missing_projects = missing_project_rows(version_panel, projects)
        if not missing_projects.empty:
            missing_base = build_project_year_skeleton(missing_projects)
            if missing_base.empty:
                print(f"Reusable 1y panel found, but {len(missing_projects)} missing projects have no valid date windows.")
            else:
                missing_panel = build_version_panel(missing_base, projects)
                version_panel = pd.concat([version_panel, missing_panel], ignore_index=True, sort=False)
                print(
                    f"Reusable 1y panel found; added {missing_projects['repo_url'].nunique()} "
                    f"missing projects / {len(missing_panel)} project-age-year rows."
                )
        else:
            print("Reusable 1y panel already covers all projects.")
    else:
        version_panel = build_version_panel(base_panel, projects)
    panel_scored = compute_handover_scores(version_panel)
    seq = build_sequence_features(panel_scored, projects)
    seq_scored = add_final_patterns(seq)

    dist_all = distribution(seq_scored, "dominance_pattern_final", include_other=True)
    dist_core = distribution(seq_scored, "dominance_pattern_final", include_other=False)
    sens, sens_projects = sensitivity_summary(seq_scored)
    thresh_sens = threshold_sensitivity(seq_scored)
    ext_summary = final_external_summary(panel_scored)

    panel_cols = [
        "company_name",
        "repo_full_name",
        "repo_url",
        "repo_slug",
        "status_in_2025",
        "survived_2025",
        "category",
        "category_label",
        "period_index",
        "period_start",
        "period_end",
        "active_months_1y",
        "active_year_1y",
        "company_dominant_1y",
        "company_commit_share_total_1y",
        "company_developer_share_total_1y",
        "breadth_modules_company_1y",
        "external_contributors_1y",
        "external_retention_1y",
        "commit_total_1y",
        "company_commit_total_1y",
        "community_handover_score_baseline",
        "community_handover_score_equal_weights",
        "community_handover_score_retention_heavy",
        "community_handover_score_contributors_heavy",
        "community_handover_score_activity_heavy",
        "community_handover_score_external_commit_space_heavy",
        "raw_read_error",
    ]
    panel_scored[[col for col in panel_cols if col in panel_scored.columns]].to_csv(
        args.indir / "h2_3_final_age_1y_panel.csv", index=False
    )
    seq_scored[final_sequence_columns(seq_scored)].to_csv(
        args.indir / "h2_3_final_sequence_features.csv", index=False
    )
    dist_all.to_csv(args.indir / "h2_3_final_pattern_by_status_all.csv", index=False)
    dist_core.to_csv(args.indir / "h2_3_final_pattern_by_status_core_only.csv", index=False)
    sens.to_csv(args.indir / "h2_3_final_handover_score_sensitivity.csv", index=False)
    sens_projects.to_csv(args.indir / "h2_3_final_handover_score_sensitivity_projects.csv", index=False)
    thresh_sens.to_csv(args.indir / "h2_3_final_rule_threshold_sensitivity.csv", index=False)
    ext_summary.to_csv(args.indir / "h2_3_final_external_contributors_by_period.csv", index=False)
    write_report(
        args.indir / "h2_3_final_summary_report.md",
        panel=panel_scored,
        seq=seq_scored,
        dist_all=dist_all,
        dist_core=dist_core,
        sens=sens,
        thresh_sens=thresh_sens,
    )

    print(f"Final panel rows     : {len(panel_scored)}")
    print(f"Final sequence rows  : {len(seq_scored)}")
    print(f"Final categories     : {', '.join(FINAL_CATEGORIES)}")
    print(f"Outputs              : {args.indir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
