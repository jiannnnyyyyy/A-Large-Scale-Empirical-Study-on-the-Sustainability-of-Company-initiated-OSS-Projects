#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Build project-level RQ3 prediction features from H1-H5 variables only."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path("<PROJECT_ROOT>")
RQ3_PROJECT_DIR = PROJECT_ROOT / "analyse1" / "RQ3" / "1"

DEFAULT_PROJECT_TABLE = (
    PROJECT_ROOT / "analyse1" / "H2" / "2" / "survival_h2" / "h2_survival_project_sample_model.csv"
)
DEFAULT_MOTIVATION_TABLE = PROJECT_ROOT / "analyse1" / "H3" / "h3_motivation_coding_3class_llm_reviewed.csv"
DEFAULT_H4_TABLE = PROJECT_ROOT / "analyse1" / "H4" / "h4_project_level_sample.csv"
DEFAULT_H5_TABLE = PROJECT_ROOT / "analyse1" / "H5" / "h5_project_collaboration_transparency.csv"

DEFAULT_FEATURE_OUTPUT = RQ3_PROJECT_DIR / "rq3_project_level_features.csv"
DEFAULT_AUDIT_OUTPUT = RQ3_PROJECT_DIR / "rq3_project_level_feature_audit.csv"

ID_COLUMNS = ["repo_full_name", "company_name", "category", "survived_2025"]

BASE_HYPOTHESIS_FEATURE_COLUMNS = [
    "h1_is_match",
    "h2_dominance_duration",
    "h2_dominance_share",
    "h4_collaboration_company_total",
    "h5_doc_transparency_score",
    "h5_issue_comment_ratio",
    "h5_pr_comment_ratio",
    "h5_reviewed_pr_ratio",
    "h5_shared_module_ratio",
]


def safe_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").fillna(0.0)


def safe_ratio(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    num = safe_numeric(numerator)
    den = safe_numeric(denominator)
    out = pd.Series(np.zeros(len(num), dtype=float), index=num.index)
    mask = den.ne(0)
    out.loc[mask] = num.loc[mask] / den.loc[mask]
    return out.replace([np.inf, -np.inf], 0.0).fillna(0.0)


def first_existing(frame: pd.DataFrame, columns: list[str], default: float = 0.0) -> pd.Series:
    for column in columns:
        if column in frame.columns:
            return frame[column]
    return pd.Series(default, index=frame.index)


def one_hot_by_repo(frame: pd.DataFrame, source_col: str, prefix: str) -> pd.DataFrame:
    if frame.empty or "repo_full_name" not in frame.columns or source_col not in frame.columns:
        return pd.DataFrame(columns=["repo_full_name"])
    values = frame[["repo_full_name", source_col]].copy()
    values["repo_full_name"] = values["repo_full_name"].astype(str)
    values[source_col] = values[source_col].fillna("").astype(str).str.strip()
    values = values[values[source_col].ne("")]
    if values.empty:
        return pd.DataFrame(columns=["repo_full_name"])
    dummies = pd.get_dummies(values[source_col], prefix=prefix, prefix_sep="__").astype(int)
    out = pd.concat([values[["repo_full_name"]].reset_index(drop=True), dummies.reset_index(drop=True)], axis=1)
    return out.groupby("repo_full_name", as_index=False).max()


def prepare_motivation_features(motivation: pd.DataFrame) -> pd.DataFrame:
    category = one_hot_by_repo(motivation, "motivation_category", "h3_motivation_category")
    subcategory = one_hot_by_repo(motivation, "motivation_subcategory_code", "h3_motivation_subcategory")
    if category.empty:
        return subcategory
    if subcategory.empty:
        return category
    return category.merge(subcategory, on="repo_full_name", how="outer").fillna(0)


def prepare_h4_features(h4: pd.DataFrame) -> pd.DataFrame:
    if h4.empty or "repo_full_name" not in h4.columns:
        return pd.DataFrame(columns=["repo_full_name", "h4_collaboration_company_total"])
    out = pd.DataFrame({"repo_full_name": h4["repo_full_name"].astype(str)})
    out["h4_collaboration_company_total"] = safe_numeric(
        first_existing(h4, ["collaboration_company_total", "commit_company_count", "sample_company_count"])
    )
    return out.groupby("repo_full_name", as_index=False).first()


def prepare_h5_features(h5: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "repo_full_name",
        "h5_doc_transparency_score",
        "h5_issue_comment_ratio",
        "h5_pr_comment_ratio",
        "h5_reviewed_pr_ratio",
        "h5_shared_module_ratio",
    ]
    if h5.empty or "repo_full_name" not in h5.columns:
        return pd.DataFrame(columns=columns)
    out = pd.DataFrame({"repo_full_name": h5["repo_full_name"].astype(str)})
    out["h5_doc_transparency_score"] = safe_numeric(first_existing(h5, ["doc_transparency_score"]))
    total_issues = first_existing(h5, ["totalIssues", "totalIssues_graphql"])
    total_prs = first_existing(h5, ["totalPullRequests", "totalPullRequests_graphql"])
    out["h5_issue_comment_ratio"] = safe_ratio(first_existing(h5, ["issues_with_comments"]), total_issues)
    out["h5_pr_comment_ratio"] = safe_ratio(first_existing(h5, ["prs_with_comments"]), total_prs)
    out["h5_reviewed_pr_ratio"] = safe_numeric(first_existing(h5, ["reviewed_pr_ratio", "pr_review_ratio_final"]))
    out["h5_shared_module_ratio"] = safe_numeric(first_existing(h5, ["shared_module_ratio"]))
    return out.groupby("repo_full_name", as_index=False).first()


def build_project_level_feature_table(
    projects: pd.DataFrame,
    motivation: pd.DataFrame,
    h4: pd.DataFrame,
    h5: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    required = {"repo_full_name", "survived_2025"}
    missing = required - set(projects.columns)
    if missing:
        raise ValueError(f"project table missing required columns: {sorted(missing)}")

    base = projects.copy()
    base["repo_full_name"] = base["repo_full_name"].astype(str)
    base = base.drop_duplicates("repo_full_name", keep="first").reset_index(drop=True)

    features = pd.DataFrame(
        {
            "repo_full_name": base["repo_full_name"],
            "company_name": first_existing(base, ["company_name"], default="").fillna("").astype(str),
            "category": first_existing(base, ["category"], default="").fillna("").astype(str),
            "survived_2025": safe_numeric(base["survived_2025"]).astype(int),
            "h1_is_match": safe_numeric(first_existing(base, ["is_match", "original_is_match"])),
            "h2_dominance_duration": safe_numeric(
                first_existing(base, ["dominance_duration", "company_dominant_months"])
            ),
            "h2_dominance_share": safe_numeric(first_existing(base, ["dominance_share", "company_dominant_share"])),
        }
    )

    motivation_features = prepare_motivation_features(motivation)
    h4_features = prepare_h4_features(h4)
    h5_features = prepare_h5_features(h5)

    found = pd.DataFrame({"repo_full_name": features["repo_full_name"]})
    found["h3_found"] = found["repo_full_name"].isin(set(motivation_features.get("repo_full_name", []))).astype(int)
    found["h4_found"] = found["repo_full_name"].isin(set(h4_features.get("repo_full_name", []))).astype(int)
    found["h5_found"] = found["repo_full_name"].isin(set(h5_features.get("repo_full_name", []))).astype(int)

    for extra in [motivation_features, h4_features, h5_features]:
        if not extra.empty:
            features = features.merge(extra, on="repo_full_name", how="left")

    for column in BASE_HYPOTHESIS_FEATURE_COLUMNS:
        if column not in features.columns:
            features[column] = 0.0

    h3_columns = [col for col in features.columns if col.startswith("h3_motivation_")]
    for column in BASE_HYPOTHESIS_FEATURE_COLUMNS + h3_columns:
        features[column] = safe_numeric(features[column])

    label_valid = projects.drop_duplicates("repo_full_name", keep="first")["survived_2025"].notna().to_numpy()
    audit = found.copy()
    audit["status"] = np.where(label_valid, "included", "excluded")
    audit["reason"] = np.where(label_valid, "", "missing_survived_2025")

    features = features[audit["status"].eq("included").to_numpy()].copy()
    ordered = ID_COLUMNS + BASE_HYPOTHESIS_FEATURE_COLUMNS + sorted(h3_columns)
    return features[ordered].fillna(0), audit


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build project-level RQ3 H1-H5 features.")
    parser.add_argument("--project-table", type=Path, default=DEFAULT_PROJECT_TABLE)
    parser.add_argument("--motivation-table", type=Path, default=DEFAULT_MOTIVATION_TABLE)
    parser.add_argument("--h4-table", type=Path, default=DEFAULT_H4_TABLE)
    parser.add_argument("--h5-table", type=Path, default=DEFAULT_H5_TABLE)
    parser.add_argument("--feature-output", type=Path, default=DEFAULT_FEATURE_OUTPUT)
    parser.add_argument("--audit-output", type=Path, default=DEFAULT_AUDIT_OUTPUT)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    features, audit = build_project_level_feature_table(
        pd.read_csv(args.project_table),
        pd.read_csv(args.motivation_table),
        pd.read_csv(args.h4_table),
        pd.read_csv(args.h5_table),
    )
    args.feature_output.parent.mkdir(parents=True, exist_ok=True)
    features.to_csv(args.feature_output, index=False)
    audit.to_csv(args.audit_output, index=False)
    print(f"wrote project-level features: {args.feature_output} rows={len(features)} cols={len(features.columns)}")
    print(f"wrote audit: {args.audit_output} rows={len(audit)}")
    print("label counts:", features["survived_2025"].value_counts().to_dict())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
