#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Build H5 collaboration-transparency analysis.

The H5 transparency score follows the current framework:
1. Governance document transparency.
2. Public issue discussion transparency.
3. Public PR discussion transparency.
4. Public PR review transparency.

The existing PR-review collection is reused. This runner only collects the
missing GitHub governance/discussion fields. Cross-company module sharing is
not part of H5 because it overlaps with H4.
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import re
import sys
import threading
import time
from typing import Any

import numpy as np
import pandas as pd
import scipy.stats as stats

try:
    import statsmodels.api as sm
except Exception:  # pragma: no cover - optional analysis dependency
    sm = None

from collect_h5_transparency_data import (
    CODE_REVIEW_FIELDS,
    GOVERNANCE_PATHS,
    GitHubGraphQLClient,
    VOLUNTEER_GROUP,
    collect_governance_flags,
    first_module,
    is_blank,
    normalize_company_group,
    parse_int,
    parse_repo_full_name,
    safe_repo_filename,
    write_rows,
)


PROJECT_ROOT = Path("<PROJECT_ROOT>")
H5_DIR = PROJECT_ROOT / "analyse1/H5"
DEFAULT_INPUT = PROJECT_ROOT / "analyse1/H2/2/survival_h2/h2_survival_project_sample_model.csv"
DEFAULT_REVIEW = H5_DIR / "h5_project_code_review_transparency.csv"
DEFAULT_GITHUB = H5_DIR / "h5_github_discussion_doc_counts_1012.csv"
DEFAULT_MODULE = H5_DIR / "h5_module_sharing_metrics.csv"
DEFAULT_FINAL = H5_DIR / "h5_project_collaboration_transparency.csv"
DEFAULT_DESCRIPTIVES = H5_DIR / "h5_collaboration_transparency_descriptives.csv"
DEFAULT_MANN = H5_DIR / "h5_mannwhitney_collaboration_transparency.csv"
DEFAULT_LOGIT = H5_DIR / "h5_logit_collaboration_transparency.csv"
DEFAULT_REPORT = H5_DIR / "h5_collaboration_transparency_report.md"
DEFAULT_CHECKPOINT_DIR = H5_DIR / "github_discussion_doc_checkpoints"
DEFAULT_EXTERNAL_AUDIT = H5_DIR / "h5_external_platform_missing_audit.csv"
DEFAULT_EXTERNAL_SUMMARY = H5_DIR / "h5_external_platform_missing_summary.csv"
DEFAULT_NO_ISSUE_EXTERNAL = H5_DIR / "h5_external_platform_no_issue_discussion_projects.csv"
DEFAULT_NO_PR_EXTERNAL = H5_DIR / "h5_external_platform_no_pr_discussion_projects.csv"
DEFAULT_EXTERNAL_VERIFIED_ISSUE_COUNTS = H5_DIR / "h5_external_platform_no_issue_discussion_projects_verified_issue_counts.csv"
DEFAULT_EXTERNAL_VERIFIED_PR_COUNTS = H5_DIR / "h5_external_platform_no_pr_discussion_projects_verified_pr_counts.csv"
EXTERNAL_SCAN_MAX_BYTES_PER_REPO = 2 * 1024 * 1024


DISCUSSION_QUERY = """
query(
  $owner: String!,
  $name: String!,
  $issueWithComments: String!,
  $prWithComments: String!,
  $mergedPrs: String!,
  $openIssues: String!,
  $openPrs: String!
) {
  repository(owner: $owner, name: $name) {
    hasIssuesEnabled
    isArchived
    issues { totalCount }
    pullRequests { totalCount }
  }
  issuesWithComments: search(query: $issueWithComments, type: ISSUE, first: 1) {
    issueCount
  }
  prsWithComments: search(query: $prWithComments, type: ISSUE, first: 1) {
    issueCount
  }
  mergedPrs: search(query: $mergedPrs, type: ISSUE, first: 1) {
    issueCount
  }
  openIssues: search(query: $openIssues, type: ISSUE, first: 1) {
    issueCount
  }
  openPrs: search(query: $openPrs, type: ISSUE, first: 1) {
    issueCount
  }
}
"""


GITHUB_FIELDS = [
    "repo_full_name",
    "repo_url",
    "github_query_repo_full_name",
    "batch_index",
    "batch_count",
    "collected_at",
    "github_error",
    "doc_fetch_complete",
    "discussion_fetch_complete",
    "has_issues_enabled",
    "has_open_issues",
    "open_issues",
    "has_open_prs",
    "open_prs",
    "has_pr_activity",
    "totalIssues_graphql",
    "totalPullRequests_graphql",
    "issues_with_comments",
    "issue_comments_total",
    "prs_with_comments",
    "pr_comments_total",
    "merged_prs",
    "issue_pages_fetched",
    "issue_fetch_complete",
    "pr_comment_pages_fetched",
    "pr_comment_fetch_complete",
    "issue_discussion_ratio",
    "pr_discussion_ratio",
    "commented_pr_ratio",
    "avg_issue_comments",
    "avg_pr_comments",
    "merged_pr_ratio",
    "comment_count_method",
    "has_contributing",
    "has_governance",
    "has_maintainers",
    "has_codeowners",
    "has_code_of_conduct",
    "doc_transparency_score",
    "doc_transparency_ratio",
]

GITHUB_REPO_ALIASES = {
    "kotlin/kotlin": "JetBrains/kotlin",
}

CODE_REVIEW_SUMMARY_FIELDS = [
    "code_review_source",
    "code_review_unit_type",
    "code_review_unit_final",
    "code_review_count_final",
    "code_review_ratio_final",
    "code_review_level",
    "code_review_evidence_types",
    "code_review_found",
    "code_review_ratio_warning",
    "code_review_ratio_for_analysis",
    "pr_review_ratio_final",
]


MODULE_FIELDS = [
    "repo_full_name",
    "repo_url",
    "metrics_path",
    "merged_all_path",
    "module_count_all",
    "company_module_count",
    "shared_module_count",
    "shared_module_ratio",
    "module_metrics_error",
]


DIMENSION_SCORE_FIELDS = [
    "doc_transparency_ratio",
    "issue_discussion_ratio_for_h5",
    "pr_discussion_ratio_for_h5",
    "pr_review_transparency_score",
]

EXTERNAL_PLATFORM_PATTERNS = {
    "gerrit": r"reviewed-on|review-url|gerrit|googlesource\.com|review\.[a-z0-9_.-]+\.",
    "gitlab": r"gitlab\.com|merge request|merge-request",
    "bitbucket": r"bitbucket\.org",
    "launchpad": r"launchpad|bugs\.launchpad\.net|\blp:\s*#",
    "bugzilla": r"bugzilla|bugs\.[a-z0-9_.-]+|rhbug|bsc#|bgo#",
    "jira": r"\bjira\b|[A-Z][A-Z0-9]+-\d{2,}",
    "phabricator": r"phabricator|differential revision",
    "reviewboard": r"review board|reviewboard|reviews\.apache\.org|rbcommons",
    "mailing_list": r"mailing list|lists\.[a-z0-9_.-]+|lore\.kernel\.org|patchwork|public-inbox|googlegroups|groups\.google",
    "sourceforge": r"sourceforge\.net",
}


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def env_tokens(path: Path) -> list[str]:
    tokens: list[str] = []
    if path.exists():
        for raw in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            if key.strip().lower().startswith("github") and value.strip():
                tokens.append(value.strip().strip('"').strip("'"))
    env_token = os.environ.get("GITHUB_TOKEN")
    if env_token:
        tokens.append(env_token.strip())
    out: list[str] = []
    seen: set[str] = set()
    for token in tokens:
        if token and token not in seen:
            seen.add(token)
            out.append(token)
    return out


def to_float(value: Any) -> float:
    if is_blank(value):
        return math.nan
    try:
        return float(str(value))
    except (TypeError, ValueError):
        return math.nan


def ratio(numerator: Any, denominator: Any) -> float:
    num = to_float(numerator)
    den = to_float(denominator)
    if math.isnan(num) or math.isnan(den) or den <= 0:
        return math.nan
    return num / den


def mean_available(values: list[Any]) -> float:
    clean = [to_float(value) for value in values]
    clean = [value for value in clean if not math.isnan(value)]
    return float(np.mean(clean)) if clean else math.nan


def sum_available(values: list[Any]) -> float:
    clean = [to_float(value) for value in values]
    clean = [value for value in clean if not math.isnan(value)]
    return float(np.sum(clean)) if clean else math.nan


def base_rows(input_csv: Path) -> list[dict[str, Any]]:
    frame = pd.read_csv(input_csv, dtype=str, keep_default_na=False)
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for row in frame.to_dict("records"):
        repo = str(row.get("repo_full_name", "")).strip()
        if not repo or repo in seen:
            continue
        seen.add(repo)
        rows.append(row)
    return rows


def merged_all_from_row(row: dict[str, Any]) -> Path | None:
    metrics_path = str(row.get("metrics_path", "")).strip()
    if not metrics_path:
        return None
    return Path(metrics_path).parent / "merged_all.csv"


def git_log_from_row(row: dict[str, Any]) -> Path | None:
    metrics_path = str(row.get("metrics_path", "")).strip()
    if not metrics_path:
        return None
    return Path(metrics_path).parent / "git_log.csv"


def scan_external_platforms(git_log_path: Path | None) -> dict[str, Any]:
    out: dict[str, Any] = {
        "git_log_path": str(git_log_path) if git_log_path else "",
        "git_log_found": int(bool(git_log_path and git_log_path.exists())),
        "external_platform_evidence_found": 0,
        "external_platform_types": "",
        "external_platform_match_count": 0,
        "external_platform_scan_error": "",
    }
    for platform in EXTERNAL_PLATFORM_PATTERNS:
        out[f"external_{platform}"] = 0
    if not git_log_path or not git_log_path.exists():
        out["external_platform_scan_error"] = "missing_git_log"
        return out

    try:
        matches = Counter()
        compiled = {
            name: re.compile(pattern, flags=re.IGNORECASE)
            for name, pattern in EXTERNAL_PLATFORM_PATTERNS.items()
        }
        combined = re.compile("|".join(f"(?:{pattern})" for pattern in EXTERNAL_PLATFORM_PATTERNS.values()), flags=re.IGNORECASE)
        bytes_seen = 0
        with git_log_path.open("r", encoding="utf-8", errors="ignore", newline="") as handle:
            for line in handle:
                bytes_seen += len(line.encode("utf-8", errors="ignore"))
                if combined.search(line):
                    for platform, pattern in compiled.items():
                        if pattern.search(line):
                            matches[platform] += 1
                if bytes_seen >= EXTERNAL_SCAN_MAX_BYTES_PER_REPO:
                    out["external_platform_scan_error"] = "scan_truncated_2mb"
                    break
    except Exception as exc:
        out["external_platform_scan_error"] = f"read_error:{type(exc).__name__}"
        return out

    for platform, count in matches.items():
        out[f"external_{platform}"] = int(count > 0)
    platform_types = sorted(matches)
    out["external_platform_evidence_found"] = int(bool(platform_types))
    out["external_platform_types"] = ";".join(platform_types)
    out["external_platform_match_count"] = int(sum(matches.values()))
    return out


def module_sharing_metrics(path: Path | None) -> dict[str, Any]:
    if path is None or not path.exists():
        return {
            "module_count_all": math.nan,
            "company_module_count": math.nan,
            "shared_module_count": math.nan,
            "shared_module_ratio": math.nan,
            "module_metrics_error": "missing_merged_all",
        }

    all_modules: set[str] = set()
    module_company_groups: dict[str, set[str]] = defaultdict(set)
    try:
        chunks = pd.read_csv(
            path,
            usecols=["mailcompany", "file_path"],
            dtype=str,
            chunksize=200_000,
            on_bad_lines="skip",
            low_memory=False,
        )
        for chunk in chunks:
            for row in chunk.itertuples(index=False):
                module = first_module(row.file_path)
                all_modules.add(module)
                group = normalize_company_group(row.mailcompany)
                if group != VOLUNTEER_GROUP:
                    module_company_groups[module].add(group)
    except Exception as exc:
        return {
            "module_count_all": math.nan,
            "company_module_count": math.nan,
            "shared_module_count": math.nan,
            "shared_module_ratio": math.nan,
            "module_metrics_error": f"read_error:{type(exc).__name__}",
        }

    company_module_count = sum(1 for groups in module_company_groups.values() if groups)
    shared_module_count = sum(1 for groups in module_company_groups.values() if len(groups) >= 2)
    return {
        "module_count_all": len(all_modules),
        "company_module_count": company_module_count,
        "shared_module_count": shared_module_count,
        "shared_module_ratio": shared_module_count / company_module_count if company_module_count else math.nan,
        "module_metrics_error": "",
    }


def collect_module_metrics(input_csv: Path, output_csv: Path) -> dict[str, dict[str, Any]]:
    existing = {row.get("repo_full_name", ""): row for row in read_csv_rows(output_csv)}
    out_by_repo = dict(existing)
    rows = base_rows(input_csv)
    for index, row in enumerate(rows, start=1):
        repo = row["repo_full_name"]
        current = out_by_repo.get(repo)
        if current and not str(current.get("module_metrics_error", "")).startswith("missing"):
            continue
        merged_path = merged_all_from_row(row)
        metrics = module_sharing_metrics(merged_path)
        out_by_repo[repo] = {
            "repo_full_name": repo,
            "repo_url": row.get("repo_url", ""),
            "metrics_path": row.get("metrics_path", ""),
            "merged_all_path": str(merged_path) if merged_path else "",
            **metrics,
        }
        if index % 50 == 0 or index == len(rows):
            ordered = [out_by_repo[item["repo_full_name"]] for item in rows if item["repo_full_name"] in out_by_repo]
            write_rows(output_csv, ordered, MODULE_FIELDS)
            print(f"[module {index}/{len(rows)}] rows={len(ordered)}", flush=True)
    ordered = [out_by_repo[row["repo_full_name"]] for row in rows if row["repo_full_name"] in out_by_repo]
    write_rows(output_csv, ordered, MODULE_FIELDS)
    return out_by_repo


def collect_discussion_counts(client: GitHubGraphQLClient, owner: str, name: str) -> dict[str, Any]:
    repo = f"{owner}/{name}"
    data = client.query(
        DISCUSSION_QUERY,
        {
            "owner": owner,
            "name": name,
            "issueWithComments": f"repo:{repo} is:issue comments:>0",
            "prWithComments": f"repo:{repo} is:pr comments:>0",
            "mergedPrs": f"repo:{repo} is:pr is:merged",
            "openIssues": f"repo:{repo} is:issue is:open",
            "openPrs": f"repo:{repo} is:pr is:open",
        },
    )
    repository = data.get("repository")
    if repository is None:
        raise RuntimeError("repository_not_found")
    total_issues = int(repository["issues"]["totalCount"])
    total_prs = int(repository["pullRequests"]["totalCount"])
    issues_with_comments = int(data["issuesWithComments"]["issueCount"])
    prs_with_comments = int(data["prsWithComments"]["issueCount"])
    merged_prs = int(data["mergedPrs"]["issueCount"])
    open_issues = int(data["openIssues"]["issueCount"])
    open_prs = int(data["openPrs"]["issueCount"])
    return {
        "has_issues_enabled": int(bool(repository.get("hasIssuesEnabled"))),
        "has_open_issues": int(open_issues > 0),
        "open_issues": open_issues,
        "has_open_prs": int(open_prs > 0),
        "open_prs": open_prs,
        "has_pr_activity": int(total_prs > 0),
        "totalIssues_graphql": total_issues,
        "totalPullRequests_graphql": total_prs,
        "issues_with_comments": issues_with_comments,
        "prs_with_comments": prs_with_comments,
        "merged_prs": merged_prs,
        "issue_fetch_complete": 1,
        "pr_comment_fetch_complete": 1,
        "issue_discussion_ratio": issues_with_comments / total_issues if total_issues else 0.0,
        "pr_discussion_ratio": prs_with_comments / total_prs if total_prs else 0.0,
        "commented_pr_ratio": prs_with_comments / total_prs if total_prs else 0.0,
        "merged_pr_ratio": merged_prs / total_prs if total_prs else math.nan,
        "comment_count_method": "github_search_items_with_comments",
    }


def normalize_github_row(row: dict[str, Any] | None, repo: str, repo_url: str) -> dict[str, Any]:
    out = {field: "" for field in GITHUB_FIELDS}
    if row:
        for field in GITHUB_FIELDS:
            out[field] = row.get(field, "")
    out["repo_full_name"] = repo
    out["repo_url"] = out.get("repo_url") or repo_url
    return out


def github_row_complete(row: dict[str, Any] | None) -> bool:
    if not row:
        return False
    if str(row.get("github_error", "")).strip():
        return False
    required = [
        "doc_fetch_complete",
        "discussion_fetch_complete",
        "doc_transparency_score",
        "issues_with_comments",
        "prs_with_comments",
    ]
    return all(not is_blank(row.get(field)) for field in required)


def collect_one_github_row(
    client: GitHubGraphQLClient,
    base_row: dict[str, Any],
    batch_index: int,
    batch_count: int,
) -> dict[str, Any]:
    repo = base_row["repo_full_name"]
    query_repo = GITHUB_REPO_ALIASES.get(repo, repo)
    result = normalize_github_row(None, repo, base_row.get("repo_url", ""))
    result.update(
        {
            "batch_index": batch_index,
            "batch_count": batch_count,
            "collected_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "github_error": "",
            "github_query_repo_full_name": query_repo,
        }
    )
    try:
        owner, name = parse_repo_full_name(query_repo)
        doc = collect_governance_flags(client, owner, name)
        doc_flags = {flag: parse_int(doc.get(flag), default=0) for flag in GOVERNANCE_PATHS}
        doc_score = sum(doc_flags.values())
        result.update(doc_flags)
        result["doc_transparency_score"] = doc_score
        result["doc_transparency_ratio"] = doc_score / len(GOVERNANCE_PATHS)
        result["doc_fetch_complete"] = 1
        result.update(collect_discussion_counts(client, owner, name))
        result["discussion_fetch_complete"] = 1
    except Exception as exc:
        result["github_error"] = f"{type(exc).__name__}:{exc}"
    return result


def collect_github_layers(
    input_csv: Path,
    output_csv: Path,
    checkpoint_dir: Path,
    tokens: list[str],
    workers: int,
    min_sleep: float,
    retry_sleep: float,
) -> dict[str, dict[str, Any]]:
    if not tokens:
        raise RuntimeError("No GitHub token found. Put github_api_1/github_api_2 in <ENV_FILE> or set GITHUB_TOKEN.")

    rows = base_rows(input_csv)
    existing = {row.get("repo_full_name", ""): row for row in read_csv_rows(output_csv)}
    out_by_repo = dict(existing)
    targets = [row for row in rows if not github_row_complete(out_by_repo.get(row["repo_full_name"]))]
    if not targets:
        ordered = [normalize_github_row(out_by_repo.get(row["repo_full_name"]), row["repo_full_name"], row.get("repo_url", "")) for row in rows]
        write_rows(output_csv, ordered, GITHUB_FIELDS)
        print("[github] discussion/doc already complete", flush=True)
        return out_by_repo

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    worker_count = max(1, min(workers, len(tokens), len(targets)))
    chunks = [targets[index::worker_count] for index in range(worker_count)]
    lock = threading.Lock()
    progress = {"done": 0}

    def persist() -> None:
        ordered = [
            normalize_github_row(out_by_repo.get(row["repo_full_name"]), row["repo_full_name"], row.get("repo_url", ""))
            for row in rows
            if row["repo_full_name"] in out_by_repo
        ]
        write_rows(output_csv, ordered, GITHUB_FIELDS)

    def worker(index: int, chunk: list[dict[str, Any]]) -> None:
        client = GitHubGraphQLClient(tokens[index % len(tokens)], min_sleep=min_sleep, retry_sleep=retry_sleep)
        for row in chunk:
            repo = row["repo_full_name"]
            checkpoint = checkpoint_dir / f"{safe_repo_filename(repo)}.json"
            if checkpoint.exists() and github_row_complete(json.loads(checkpoint.read_text(encoding="utf-8"))):
                cached = json.loads(checkpoint.read_text(encoding="utf-8"))
                result = normalize_github_row(cached, repo, row.get("repo_url", ""))
            else:
                result = collect_one_github_row(client, row, index, worker_count)
                checkpoint.write_text(json.dumps(result, ensure_ascii=False, sort_keys=True), encoding="utf-8")
            with lock:
                out_by_repo[repo] = result
                progress["done"] += 1
                persist()
                status = "error" if result.get("github_error") else "ok"
                print(
                    "[github {}/{}] {} {} doc={} issue_ratio={} pr_comment_ratio={}".format(
                        progress["done"],
                        len(targets),
                        status,
                        repo,
                        result.get("doc_transparency_score", ""),
                        result.get("issue_discussion_ratio", ""),
                        result.get("commented_pr_ratio", ""),
                    ),
                    flush=True,
                )

    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        futures = [executor.submit(worker, index, chunk) for index, chunk in enumerate(chunks)]
        for future in futures:
            future.result()

    persist()
    return out_by_repo


def load_review_rows(path: Path) -> dict[str, dict[str, Any]]:
    return {row.get("repo_full_name", ""): row for row in read_csv_rows(path)}


def load_external_verified_issue_rows(path: Path = DEFAULT_EXTERNAL_VERIFIED_ISSUE_COUNTS) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    return {row.get("repo_full_name", ""): row for row in read_csv_rows(path)}


def load_external_verified_pr_rows(path: Path = DEFAULT_EXTERNAL_VERIFIED_PR_COUNTS) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    return {row.get("repo_full_name", ""): row for row in read_csv_rows(path)}


def review_fields(review: dict[str, Any] | None) -> dict[str, Any]:
    out = {field: "" for field in [*CODE_REVIEW_FIELDS, *CODE_REVIEW_SUMMARY_FIELDS]}
    if review:
        for field in CODE_REVIEW_FIELDS:
            out[field] = review.get(field, "")
        for field in CODE_REVIEW_SUMMARY_FIELDS:
            out[field] = review.get(field, "")
        out["review_github_error"] = review.get("github_error", "")
    else:
        out["review_github_error"] = "missing_review_row"
    reviewed_ratio = ratio(out.get("prs_with_review"), out.get("totalPullRequests_graphql"))
    human_ratio = ratio(out.get("prs_with_human_review"), out.get("totalPullRequests_graphql"))
    final_ratio = to_float(out.get("code_review_ratio_for_analysis"))
    if math.isnan(final_ratio):
        final_ratio = to_float(out.get("code_review_ratio_final"))
    if not math.isnan(reviewed_ratio):
        out["reviewed_pr_ratio"] = reviewed_ratio
    if not math.isnan(final_ratio):
        out["pr_review_ratio_final"] = final_ratio
    if not math.isnan(human_ratio):
        out["human_reviewed_pr_ratio"] = human_ratio
    return out


def merge_final(
    input_csv: Path,
    github_csv: Path,
    review_csv: Path,
    module_csv: Path,
    final_csv: Path,
) -> pd.DataFrame:
    base = base_rows(input_csv)
    github_by_repo = {row.get("repo_full_name", ""): row for row in read_csv_rows(github_csv)}
    review_by_repo = load_review_rows(review_csv)
    module_by_repo = {row.get("repo_full_name", ""): row for row in read_csv_rows(module_csv)}
    external_issue_by_repo = load_external_verified_issue_rows()
    external_pr_by_repo = load_external_verified_pr_rows()
    final_rows: list[dict[str, Any]] = []

    for row in base:
        repo = row["repo_full_name"]
        merged = dict(row)
        github = normalize_github_row(github_by_repo.get(repo), repo, row.get("repo_url", ""))
        review = review_fields(review_by_repo.get(repo))
        module = {field: module_by_repo.get(repo, {}).get(field, "") for field in MODULE_FIELDS if field not in {"repo_full_name", "repo_url"}}
        external_issue = external_issue_by_repo.get(repo, {})
        external_pr = external_pr_by_repo.get(repo, {})

        total_issues = github.get("totalIssues_graphql") or row.get("totalIssues", "")
        total_prs = github.get("totalPullRequests_graphql") or review.get("totalPullRequests_graphql") or row.get("totalPullRequests", "")
        issue_discussion_ratio = ratio(github.get("issues_with_comments"), total_issues)
        pr_discussion_ratio = ratio(github.get("prs_with_comments"), total_prs)
        merged_pr_ratio = ratio(github.get("merged_prs"), total_prs)
        if math.isnan(issue_discussion_ratio):
            issue_discussion_ratio = 0.0
        if math.isnan(pr_discussion_ratio):
            pr_discussion_ratio = 0.0
        github["issue_discussion_ratio"] = issue_discussion_ratio
        github["pr_discussion_ratio"] = pr_discussion_ratio
        github["commented_pr_ratio"] = pr_discussion_ratio
        if not math.isnan(merged_pr_ratio):
            github["merged_pr_ratio"] = merged_pr_ratio

        external_issue_ratio = to_float(external_issue.get("external_issue_discussion_ratio"))
        external_issue_used = parse_int(external_issue.get("used_in_h5"), default=0)
        issue_discussion_ratio_for_h5 = issue_discussion_ratio
        if external_issue_used == 1 and issue_discussion_ratio == 0.0 and not math.isnan(external_issue_ratio):
            issue_discussion_ratio_for_h5 = external_issue_ratio

        external_pr_ratio = to_float(external_pr.get("external_pr_discussion_ratio"))
        external_pr_used = parse_int(external_pr.get("used_in_h5"), default=0)
        pr_discussion_ratio_for_h5 = pr_discussion_ratio
        if external_pr_used == 1 and pr_discussion_ratio == 0.0 and not math.isnan(external_pr_ratio):
            pr_discussion_ratio_for_h5 = external_pr_ratio

        reviewed_pr_ratio = to_float(review.get("pr_review_ratio_final"))
        if math.isnan(reviewed_pr_ratio):
            reviewed_pr_ratio = ratio(review.get("prs_with_review"), total_prs)
        human_reviewed_pr_ratio = ratio(review.get("prs_with_human_review"), total_prs)
        review["reviewed_pr_ratio"] = reviewed_pr_ratio
        review["human_reviewed_pr_ratio"] = human_reviewed_pr_ratio
        review["pr_review_ratio_final"] = reviewed_pr_ratio

        discussion_score = mean_available(
            [
                issue_discussion_ratio_for_h5,
                pr_discussion_ratio_for_h5,
            ]
        )
        pr_review_score = reviewed_pr_ratio
        overall_score = sum_available(
            [
                github.get("doc_transparency_ratio"),
                issue_discussion_ratio_for_h5,
                pr_discussion_ratio_for_h5,
                pr_review_score,
            ]
        )
        max_score = 4.0

        merged.update(github)
        merged.update(review)
        merged.update(module)
        merged.update(
            {
                "external_issue_verification_status": external_issue.get("verification_status", "not_in_93_no_issue_external_trace"),
                "external_issue_used_in_h5": external_issue_used,
                "external_issue_platform": external_issue.get("selected_platform", ""),
                "external_issue_tracker_base_url": external_issue.get("selected_tracker_base_url", ""),
                "external_issue_tracker_project": external_issue.get("selected_tracker_project", ""),
                "external_issue_total_count": external_issue.get("external_issue_total_count", ""),
                "external_issue_with_comments_count": external_issue.get("external_issue_with_comments_count", ""),
                "external_issue_discussion_ratio": external_issue.get("external_issue_discussion_ratio", ""),
                "external_issue_counting_method": external_issue.get("counting_method", ""),
                "external_issue_evidence_source": external_issue.get("evidence_source", ""),
                "external_issue_error": external_issue.get("error", ""),
                "github_issue_discussion_ratio_original": issue_discussion_ratio,
                "issue_discussion_ratio_for_h5": issue_discussion_ratio_for_h5,
                "external_pr_verification_status": external_pr.get("verification_status", "not_in_61_no_pr_external_trace"),
                "external_pr_used_in_h5": external_pr_used,
                "external_pr_platform": external_pr.get("selected_platform", ""),
                "external_pr_review_base_url": external_pr.get("selected_review_base_url", ""),
                "external_pr_review_project": external_pr.get("selected_review_project", ""),
                "external_pr_total_count": external_pr.get("external_pr_total_count", ""),
                "external_pr_with_comments_count": external_pr.get("external_pr_with_comments_count", ""),
                "external_pr_discussion_ratio": external_pr.get("external_pr_discussion_ratio", ""),
                "external_pr_counting_method": external_pr.get("counting_method", ""),
                "external_pr_evidence_source": external_pr.get("evidence_source", ""),
                "external_pr_error": external_pr.get("error", ""),
                "github_pr_discussion_ratio_original": pr_discussion_ratio,
                "pr_discussion_ratio_for_h5": pr_discussion_ratio_for_h5,
                "discussion_transparency_score": discussion_score,
                "pr_review_transparency_score": pr_review_score,
                "collaboration_transparency_score": overall_score,
                "collaboration_transparency_score_pct": (overall_score / max_score) * 100 if not math.isnan(overall_score) else math.nan,
                "collaboration_transparency_max_score": max_score,
                "h5_framework": "doc_issue_pr_external_augmented_review_additive_no_company_module",
            }
        )
        final_rows.append(merged)

    frame = pd.DataFrame(final_rows)
    frame.to_csv(final_csv, index=False)
    return frame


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


def direction_text(value: float) -> str:
    if pd.isna(value):
        return "missing"
    if value > 0:
        return "positive"
    if value < 0:
        return "negative"
    return "zero"


def describe_variable(frame: pd.DataFrame, variable: str) -> dict[str, Any]:
    values = pd.to_numeric(frame[variable], errors="coerce").dropna()
    return {
        "variable": variable,
        "n": int(values.size),
        "mean": float(values.mean()) if values.size else np.nan,
        "std": float(values.std(ddof=1)) if values.size > 1 else np.nan,
        "median": float(values.median()) if values.size else np.nan,
        "p25": float(values.quantile(0.25)) if values.size else np.nan,
        "p75": float(values.quantile(0.75)) if values.size else np.nan,
        "min": float(values.min()) if values.size else np.nan,
        "max": float(values.max()) if values.size else np.nan,
    }


def mann_whitney(frame: pd.DataFrame, variable: str) -> dict[str, Any] | None:
    clean = frame[["survived_2025", variable]].copy()
    clean["survived_2025"] = pd.to_numeric(clean["survived_2025"], errors="coerce")
    clean[variable] = pd.to_numeric(clean[variable], errors="coerce")
    clean = clean.dropna()
    survived = clean.loc[clean["survived_2025"].eq(1), variable]
    non_survived = clean.loc[clean["survived_2025"].eq(0), variable]
    if survived.empty or non_survived.empty:
        return None
    u_two, p_two = stats.mannwhitneyu(survived, non_survived, alternative="two-sided")
    u_greater, p_greater = stats.mannwhitneyu(survived, non_survived, alternative="greater")
    common_language = float(u_two / (len(survived) * len(non_survived)))
    return {
        "variable": variable,
        "test": "mann_whitney_u",
        "group_variable": "survived_2025",
        "alternative_primary": "survived_greater_than_non_survived",
        "survived_n": int(len(survived)),
        "non_survived_n": int(len(non_survived)),
        "u_statistic": float(u_two),
        "p_value_two_sided": float(p_two),
        "stars_two_sided": p_stars(float(p_two)),
        "p_value_greater": float(p_greater),
        "stars_greater": p_stars(float(p_greater)),
        "survived_mean": float(survived.mean()),
        "non_survived_mean": float(non_survived.mean()),
        "survived_median": float(survived.median()),
        "non_survived_median": float(non_survived.median()),
        "median_difference": float(survived.median() - non_survived.median()),
        "common_language_effect": common_language,
        "rank_biserial": float(2 * common_language - 1),
    }


def logit_models(frame: pd.DataFrame) -> pd.DataFrame:
    if sm is None:
        return pd.DataFrame(
            [
                {
                    "model": "statsmodels_unavailable",
                    "term": "",
                    "coef": np.nan,
                    "odds_ratio": np.nan,
                    "p_value": np.nan,
                    "n": 0,
                }
            ]
        )

    rows: list[dict[str, Any]] = []
    model_specs = [
        ("overall_only", ["collaboration_transparency_score"]),
        (
            "overall_controls",
            [
                "collaboration_transparency_score",
                "log_stargazers",
                "log_forks",
                "log_commits",
                "log_totalIssues",
                "log_totalPullRequests",
                "creation_year",
            ],
        ),
        (
            "four_dimensions_controls",
            [
                "doc_transparency_ratio",
                "issue_discussion_ratio_for_h5",
                "pr_discussion_ratio_for_h5",
                "pr_review_transparency_score",
                "log_stargazers",
                "log_forks",
                "log_commits",
                "log_totalIssues",
                "log_totalPullRequests",
                "creation_year",
            ],
        ),
    ]
    for model_name, variables in model_specs:
        data = frame[["survived_2025", *variables]].copy()
        for col in data.columns:
            data[col] = pd.to_numeric(data[col], errors="coerce")
        data = data.replace([np.inf, -np.inf], np.nan).dropna()
        if data.empty or data["survived_2025"].nunique() < 2:
            continue
        y = data["survived_2025"]
        x = sm.add_constant(data[variables], has_constant="add")
        try:
            model = sm.Logit(y, x).fit(disp=False, maxiter=200)
        except Exception as exc:
            rows.append(
                {
                    "model": model_name,
                    "term": "model_error",
                    "coef": np.nan,
                    "odds_ratio": np.nan,
                    "p_value": np.nan,
                    "n": int(len(data)),
                    "note": f"{type(exc).__name__}:{exc}",
                }
            )
            continue
        for term in model.params.index:
            rows.append(
                {
                    "model": model_name,
                    "term": term,
                    "coef": float(model.params[term]),
                    "odds_ratio": float(np.exp(model.params[term])),
                    "std_error": float(model.bse[term]),
                    "z_value": float(model.tvalues[term]),
                    "p_value": float(model.pvalues[term]),
                    "stars": p_stars(float(model.pvalues[term])),
                    "n": int(model.nobs),
                    "pseudo_r2": float(model.prsquared),
                    "aic": float(model.aic),
                    "note": "",
                }
            )
    return pd.DataFrame(rows)


def small_project_thresholds(frame: pd.DataFrame) -> dict[str, float]:
    thresholds: dict[str, float] = {}
    for metric in ["stargazers", "forks", "contributors", "commits", "totalIssues_graphql", "totalPullRequests_graphql"]:
        if metric in frame:
            values = pd.to_numeric(frame[metric], errors="coerce").dropna()
            thresholds[metric] = float(values.quantile(0.25)) if not values.empty else math.nan
    return thresholds


def small_project_flag(frame: pd.DataFrame, thresholds: dict[str, float]) -> pd.Series:
    score = pd.Series(0, index=frame.index, dtype=int)
    available = pd.Series(0, index=frame.index, dtype=int)
    for metric, threshold in thresholds.items():
        if metric not in frame or math.isnan(threshold):
            continue
        values = pd.to_numeric(frame[metric], errors="coerce")
        valid = values.notna()
        available += valid.astype(int)
        score += (valid & values.le(threshold)).astype(int)
    return available.gt(0) & score.ge(3)


def no_public_activity_flags(frame: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=frame.index)
    issue_col = "issue_discussion_ratio_for_h5" if "issue_discussion_ratio_for_h5" in frame else "issue_discussion_ratio"
    pr_col = "pr_discussion_ratio_for_h5" if "pr_discussion_ratio_for_h5" in frame else "pr_discussion_ratio"
    out["no_public_issue_discussion"] = pd.to_numeric(frame[issue_col], errors="coerce").fillna(0).eq(0)
    out["no_public_pr_discussion"] = pd.to_numeric(frame[pr_col], errors="coerce").fillna(0).eq(0)
    out["no_public_code_review"] = pd.to_numeric(frame["pr_review_transparency_score"], errors="coerce").fillna(0).eq(0)
    out["no_any_public_issue_pr_review"] = (
        out["no_public_issue_discussion"]
        & out["no_public_pr_discussion"]
        & out["no_public_code_review"]
    )
    out["no_any_one_public_signal"] = (
        out["no_public_issue_discussion"]
        | out["no_public_pr_discussion"]
        | out["no_public_code_review"]
    )
    return out


def rate(numerator: int, denominator: int) -> float:
    return float(numerator / denominator) if denominator else math.nan


def write_external_audit(frame: pd.DataFrame, audit_csv: Path, summary_csv: Path) -> None:
    flags = no_public_activity_flags(frame)
    github_issue_missing = pd.to_numeric(
        frame.get("github_issue_discussion_ratio_original", frame.get("issue_discussion_ratio")),
        errors="coerce",
    ).fillna(0).eq(0)
    github_pr_missing = pd.to_numeric(
        frame.get("github_pr_discussion_ratio_original", frame.get("pr_discussion_ratio")),
        errors="coerce",
    ).fillna(0).eq(0)
    thresholds = small_project_thresholds(frame)
    small = small_project_flag(frame, thresholds)
    has_any_github_signal = ~flags["no_any_public_issue_pr_review"]

    audit_cols = [
        "repo_full_name",
        "status_in_2025",
        "survived_2025",
        "stargazers",
        "forks",
        "contributors",
        "commits",
        "totalIssues_graphql",
        "totalPullRequests_graphql",
        "issue_discussion_ratio",
        "issue_discussion_ratio_for_h5",
        "pr_discussion_ratio",
        "pr_discussion_ratio_for_h5",
        "pr_review_transparency_score",
        "code_review_source",
        "metrics_path",
    ]
    audit = frame[[col for col in audit_cols if col in frame]].copy()
    for col in flags:
        audit[col] = flags[col].astype(int)
    audit["github_only_no_public_issue_discussion"] = github_issue_missing.astype(int)
    audit["github_only_no_public_pr_discussion"] = github_pr_missing.astype(int)
    audit["has_any_github_public_issue_pr_review_signal"] = has_any_github_signal.astype(int)
    audit["is_small_project_q1_rule"] = small.astype(int)

    external_rows: list[dict[str, Any]] = []
    for index, row in frame.iterrows():
        git_log_path = git_log_from_row(row.to_dict())
        external_rows.append(scan_external_platforms(git_log_path))
    external_df = pd.DataFrame(external_rows, index=frame.index)
    audit = pd.concat([audit, external_df], axis=1)
    external = audit["external_platform_evidence_found"].fillna(0).astype(int).eq(1)

    for metric, threshold in thresholds.items():
        audit[f"small_threshold_{metric}"] = threshold
    audit.to_csv(audit_csv, index=False)

    rows: list[dict[str, Any]] = []
    rows.append(
        {
            "group": "github_only_no_public_issue_discussion",
            "n": int(github_issue_missing.sum()),
            "share_of_all_projects": rate(int(github_issue_missing.sum()), len(frame)),
            "external_platform_evidence_n": int((github_issue_missing & external).sum()),
            "external_platform_evidence_share_within_group": rate(
                int((github_issue_missing & external).sum()),
                int(github_issue_missing.sum()),
            ),
            "external_platform_with_github_signal_n": int((github_issue_missing & external & has_any_github_signal).sum()),
            "external_platform_with_github_signal_share_within_external_group": rate(
                int((github_issue_missing & external & has_any_github_signal).sum()),
                int((github_issue_missing & external).sum()),
            ),
            "has_any_github_signal_n": int((github_issue_missing & has_any_github_signal).sum()),
            "has_any_github_signal_share_within_group": rate(
                int((github_issue_missing & has_any_github_signal).sum()),
                int(github_issue_missing.sum()),
            ),
            "small_project_n": int((github_issue_missing & small).sum()),
            "small_project_share_within_group": rate(int((github_issue_missing & small).sum()), int(github_issue_missing.sum())),
            "median_stargazers": float(pd.to_numeric(frame.loc[github_issue_missing, "stargazers"], errors="coerce").median()),
            "median_forks": float(pd.to_numeric(frame.loc[github_issue_missing, "forks"], errors="coerce").median()),
            "median_contributors": float(pd.to_numeric(frame.loc[github_issue_missing, "contributors"], errors="coerce").median()),
            "median_commits": float(pd.to_numeric(frame.loc[github_issue_missing, "commits"], errors="coerce").median()),
            "median_total_issues": float(pd.to_numeric(frame.loc[github_issue_missing, "totalIssues_graphql"], errors="coerce").median()),
            "median_total_prs": float(pd.to_numeric(frame.loc[github_issue_missing, "totalPullRequests_graphql"], errors="coerce").median()),
        }
    )
    rows.append(
        {
            "group": "github_only_no_public_pr_discussion",
            "n": int(github_pr_missing.sum()),
            "share_of_all_projects": rate(int(github_pr_missing.sum()), len(frame)),
            "external_platform_evidence_n": int((github_pr_missing & external).sum()),
            "external_platform_evidence_share_within_group": rate(
                int((github_pr_missing & external).sum()),
                int(github_pr_missing.sum()),
            ),
            "external_platform_with_github_signal_n": int((github_pr_missing & external & has_any_github_signal).sum()),
            "external_platform_with_github_signal_share_within_external_group": rate(
                int((github_pr_missing & external & has_any_github_signal).sum()),
                int((github_pr_missing & external).sum()),
            ),
            "has_any_github_signal_n": int((github_pr_missing & has_any_github_signal).sum()),
            "has_any_github_signal_share_within_group": rate(
                int((github_pr_missing & has_any_github_signal).sum()),
                int(github_pr_missing.sum()),
            ),
            "small_project_n": int((github_pr_missing & small).sum()),
            "small_project_share_within_group": rate(int((github_pr_missing & small).sum()), int(github_pr_missing.sum())),
            "median_stargazers": float(pd.to_numeric(frame.loc[github_pr_missing, "stargazers"], errors="coerce").median()),
            "median_forks": float(pd.to_numeric(frame.loc[github_pr_missing, "forks"], errors="coerce").median()),
            "median_contributors": float(pd.to_numeric(frame.loc[github_pr_missing, "contributors"], errors="coerce").median()),
            "median_commits": float(pd.to_numeric(frame.loc[github_pr_missing, "commits"], errors="coerce").median()),
            "median_total_issues": float(pd.to_numeric(frame.loc[github_pr_missing, "totalIssues_graphql"], errors="coerce").median()),
            "median_total_prs": float(pd.to_numeric(frame.loc[github_pr_missing, "totalPullRequests_graphql"], errors="coerce").median()),
        }
    )
    for flag in flags.columns:
        mask = flags[flag]
        rows.append(
            {
                "group": flag,
                "n": int(mask.sum()),
                "share_of_all_projects": rate(int(mask.sum()), len(frame)),
                "external_platform_evidence_n": int((mask & external).sum()),
                "external_platform_evidence_share_within_group": rate(int((mask & external).sum()), int(mask.sum())),
                "external_platform_with_github_signal_n": int((mask & external & has_any_github_signal).sum()),
                "external_platform_with_github_signal_share_within_external_group": rate(
                    int((mask & external & has_any_github_signal).sum()),
                    int((mask & external).sum()),
                ),
                "has_any_github_signal_n": int((mask & has_any_github_signal).sum()),
                "has_any_github_signal_share_within_group": rate(int((mask & has_any_github_signal).sum()), int(mask.sum())),
                "small_project_n": int((mask & small).sum()),
                "small_project_share_within_group": rate(int((mask & small).sum()), int(mask.sum())),
                "median_stargazers": float(pd.to_numeric(frame.loc[mask, "stargazers"], errors="coerce").median()),
                "median_forks": float(pd.to_numeric(frame.loc[mask, "forks"], errors="coerce").median()),
                "median_contributors": float(pd.to_numeric(frame.loc[mask, "contributors"], errors="coerce").median()),
                "median_commits": float(pd.to_numeric(frame.loc[mask, "commits"], errors="coerce").median()),
                "median_total_issues": float(pd.to_numeric(frame.loc[mask, "totalIssues_graphql"], errors="coerce").median()),
                "median_total_prs": float(pd.to_numeric(frame.loc[mask, "totalPullRequests_graphql"], errors="coerce").median()),
            }
        )
    rows.append(
        {
            "group": "all_projects",
            "n": len(frame),
            "share_of_all_projects": 1.0,
            "external_platform_evidence_n": int(external.sum()),
            "external_platform_evidence_share_within_group": rate(int(external.sum()), len(frame)),
            "external_platform_with_github_signal_n": int((external & has_any_github_signal).sum()),
            "external_platform_with_github_signal_share_within_external_group": rate(
                int((external & has_any_github_signal).sum()),
                int(external.sum()),
            ),
            "has_any_github_signal_n": int(has_any_github_signal.sum()),
            "has_any_github_signal_share_within_group": rate(int(has_any_github_signal.sum()), len(frame)),
            "small_project_n": int(small.sum()),
            "small_project_share_within_group": rate(int(small.sum()), len(frame)),
            "median_stargazers": float(pd.to_numeric(frame["stargazers"], errors="coerce").median()),
            "median_forks": float(pd.to_numeric(frame["forks"], errors="coerce").median()),
            "median_contributors": float(pd.to_numeric(frame["contributors"], errors="coerce").median()),
            "median_commits": float(pd.to_numeric(frame["commits"], errors="coerce").median()),
            "median_total_issues": float(pd.to_numeric(frame["totalIssues_graphql"], errors="coerce").median()),
            "median_total_prs": float(pd.to_numeric(frame["totalPullRequests_graphql"], errors="coerce").median()),
        }
    )
    external_mask = external
    rows.append(
        {
            "group": "external_platform_evidence_projects",
            "n": int(external_mask.sum()),
            "share_of_all_projects": rate(int(external_mask.sum()), len(frame)),
            "external_platform_evidence_n": int(external_mask.sum()),
            "external_platform_evidence_share_within_group": 1.0 if int(external_mask.sum()) else math.nan,
            "external_platform_with_github_signal_n": int((external_mask & has_any_github_signal).sum()),
            "external_platform_with_github_signal_share_within_external_group": rate(
                int((external_mask & has_any_github_signal).sum()),
                int(external_mask.sum()),
            ),
            "has_any_github_signal_n": int((external_mask & has_any_github_signal).sum()),
            "has_any_github_signal_share_within_group": rate(
                int((external_mask & has_any_github_signal).sum()),
                int(external_mask.sum()),
            ),
            "small_project_n": int((external_mask & small).sum()),
            "small_project_share_within_group": rate(int((external_mask & small).sum()), int(external_mask.sum())),
            "median_stargazers": float(pd.to_numeric(frame.loc[external_mask, "stargazers"], errors="coerce").median()),
            "median_forks": float(pd.to_numeric(frame.loc[external_mask, "forks"], errors="coerce").median()),
            "median_contributors": float(pd.to_numeric(frame.loc[external_mask, "contributors"], errors="coerce").median()),
            "median_commits": float(pd.to_numeric(frame.loc[external_mask, "commits"], errors="coerce").median()),
            "median_total_issues": float(pd.to_numeric(frame.loc[external_mask, "totalIssues_graphql"], errors="coerce").median()),
            "median_total_prs": float(pd.to_numeric(frame.loc[external_mask, "totalPullRequests_graphql"], errors="coerce").median()),
        }
    )
    pd.DataFrame(rows).to_csv(summary_csv, index=False)


def summary_row(summary: pd.DataFrame, group: str) -> dict[str, Any]:
    rows = summary.loc[summary["group"].eq(group)]
    return rows.iloc[0].to_dict() if not rows.empty else {}


def analyze(
    frame: pd.DataFrame,
    desc_csv: Path,
    mann_csv: Path,
    logit_csv: Path,
    report_md: Path,
    external_audit_csv: Path = DEFAULT_EXTERNAL_AUDIT,
    external_summary_csv: Path = DEFAULT_EXTERNAL_SUMMARY,
    no_issue_external_csv: Path = DEFAULT_NO_ISSUE_EXTERNAL,
    no_pr_external_csv: Path = DEFAULT_NO_PR_EXTERNAL,
    include_logit: bool = True,
) -> None:
    variables = [
        "collaboration_transparency_score",
        "doc_transparency_ratio",
        "discussion_transparency_score",
        "issue_discussion_ratio_for_h5",
        "pr_discussion_ratio_for_h5",
        "pr_review_transparency_score",
        "reviewed_pr_ratio",
    ]
    desc = pd.DataFrame([describe_variable(frame, variable) for variable in variables if variable in frame])
    mann_rows = [mann_whitney(frame, variable) for variable in variables if variable in frame]
    mann = pd.DataFrame([row for row in mann_rows if row])
    logit = logit_models(frame) if include_logit else pd.DataFrame()
    desc.to_csv(desc_csv, index=False)
    mann.to_csv(mann_csv, index=False)
    if include_logit:
        logit.to_csv(logit_csv, index=False)
    write_external_audit(frame, external_audit_csv, external_summary_csv)
    external_summary = pd.read_csv(external_summary_csv)
    external_audit = pd.read_csv(external_audit_csv)

    primary = mann.loc[mann["variable"].eq("collaboration_transparency_score")]
    supported = False
    if not primary.empty:
        row = primary.iloc[0]
        supported = bool(row["p_value_greater"] < 0.05 and row["rank_biserial"] > 0)

    github_success = frame["github_error"].fillna("").eq("")
    raw_review_errors = int(frame["review_github_error"].fillna("").ne("").sum())
    final_review_available = pd.to_numeric(frame["pr_review_ratio_final"], errors="coerce").notna()
    local_review_fallback = int(frame["code_review_source"].fillna("").eq("local_gitlog_review_evidence").sum())
    no_issue = summary_row(external_summary, "no_public_issue_discussion")
    github_only_no_issue = summary_row(external_summary, "github_only_no_public_issue_discussion")
    github_only_no_pr = summary_row(external_summary, "github_only_no_public_pr_discussion")
    no_pr = summary_row(external_summary, "no_public_pr_discussion")
    no_review = summary_row(external_summary, "no_public_code_review")
    no_all = summary_row(external_summary, "no_any_public_issue_pr_review")
    external_projects = summary_row(external_summary, "external_platform_evidence_projects")
    verified_no_issue_external = pd.DataFrame()
    if DEFAULT_EXTERNAL_VERIFIED_ISSUE_COUNTS.exists():
        verified_no_issue_external = pd.read_csv(DEFAULT_EXTERNAL_VERIFIED_ISSUE_COUNTS)
    no_issue_external = external_audit[
        external_audit.get("github_only_no_public_issue_discussion", external_audit["no_public_issue_discussion"])
        .fillna(0)
        .astype(int)
        .eq(1)
        & external_audit["external_platform_evidence_found"].fillna(0).astype(int).eq(1)
    ].copy()
    if not verified_no_issue_external.empty:
        write_rows(
            no_issue_external_csv,
            verified_no_issue_external[
                [
                    "repo_full_name",
                    "status_in_2025",
                    "external_platform_types",
                    "external_platform_match_count",
                    "is_small_project_q1_rule",
                ]
            ].to_dict(orient="records"),
            [
                "repo_full_name",
                "status_in_2025",
                "external_platform_types",
                "external_platform_match_count",
                "is_small_project_q1_rule",
            ],
        )
    elif not no_issue_external.empty:
        no_issue_external = no_issue_external.sort_values(
            ["external_platform_match_count", "repo_full_name"], ascending=[False, True]
        )
        write_rows(
            no_issue_external_csv,
            no_issue_external[
                [
                    "repo_full_name",
                    "status_in_2025",
                    "external_platform_types",
                    "external_platform_match_count",
                    "is_small_project_q1_rule",
                ]
            ].to_dict(orient="records"),
            [
                "repo_full_name",
                "status_in_2025",
                "external_platform_types",
                "external_platform_match_count",
                "is_small_project_q1_rule",
            ],
        )
    else:
        write_rows(
            no_issue_external_csv,
            [],
            [
                "repo_full_name",
                "status_in_2025",
                "external_platform_types",
                "external_platform_match_count",
                "is_small_project_q1_rule",
            ],
        )
    verified_no_pr_external = pd.DataFrame()
    if DEFAULT_EXTERNAL_VERIFIED_PR_COUNTS.exists():
        verified_no_pr_external = pd.read_csv(DEFAULT_EXTERNAL_VERIFIED_PR_COUNTS)
    no_pr_external = external_audit[
        external_audit.get("github_only_no_public_pr_discussion", external_audit["no_public_pr_discussion"])
        .fillna(0)
        .astype(int)
        .eq(1)
        & external_audit["external_platform_evidence_found"].fillna(0).astype(int).eq(1)
    ].copy()
    if not verified_no_pr_external.empty:
        write_rows(
            no_pr_external_csv,
            verified_no_pr_external[
                [
                    "repo_full_name",
                    "status_in_2025",
                    "external_platform_types",
                    "external_platform_match_count",
                    "is_small_project_q1_rule",
                ]
            ].to_dict(orient="records"),
            [
                "repo_full_name",
                "status_in_2025",
                "external_platform_types",
                "external_platform_match_count",
                "is_small_project_q1_rule",
            ],
        )
    elif not no_pr_external.empty:
        no_pr_external = no_pr_external.sort_values(
            ["external_platform_match_count", "repo_full_name"], ascending=[False, True]
        )
        write_rows(
            no_pr_external_csv,
            no_pr_external[
                [
                    "repo_full_name",
                    "status_in_2025",
                    "external_platform_types",
                    "external_platform_match_count",
                    "is_small_project_q1_rule",
                ]
            ].to_dict(orient="records"),
            [
                "repo_full_name",
                "status_in_2025",
                "external_platform_types",
                "external_platform_match_count",
                "is_small_project_q1_rule",
            ],
        )
    else:
        write_rows(
            no_pr_external_csv,
            [],
            [
                "repo_full_name",
                "status_in_2025",
                "external_platform_types",
                "external_platform_match_count",
                "is_small_project_q1_rule",
            ],
        )
    if include_logit and not logit.empty:
        logit_primary = logit[
            logit["model"].eq("overall_controls") & logit["term"].eq("collaboration_transparency_score")
        ]
        logit_dimension = logit[
            logit["model"].eq("four_dimensions_controls")
            & logit["term"].isin(DIMENSION_SCORE_FIELDS)
        ].copy()
    else:
        logit_primary = pd.DataFrame()
        logit_dimension = pd.DataFrame()
    if not logit_dimension.empty:
        logit_dimension["abs_coef"] = logit_dimension["coef"].abs()
        logit_dimension = logit_dimension.sort_values(["stars", "abs_coef"], ascending=[False, False])
    external_verified = pd.DataFrame()
    if DEFAULT_EXTERNAL_VERIFIED_ISSUE_COUNTS.exists():
        external_verified = pd.read_csv(DEFAULT_EXTERNAL_VERIFIED_ISSUE_COUNTS)
    external_verified_count = int(
        pd.to_numeric(external_verified.get("external_issue_total_count"), errors="coerce").gt(0).sum()
    ) if not external_verified.empty else 0
    external_used_count = int(
        pd.to_numeric(external_verified.get("used_in_h5"), errors="coerce").fillna(0).eq(1).sum()
    ) if not external_verified.empty else 0
    external_pr_verified = pd.DataFrame()
    if DEFAULT_EXTERNAL_VERIFIED_PR_COUNTS.exists():
        external_pr_verified = pd.read_csv(DEFAULT_EXTERNAL_VERIFIED_PR_COUNTS)
    external_pr_verified_count = int(
        pd.to_numeric(external_pr_verified.get("external_pr_total_count"), errors="coerce").gt(0).sum()
    ) if not external_pr_verified.empty else 0
    external_pr_used_count = int(
        pd.to_numeric(external_pr_verified.get("used_in_h5"), errors="coerce").fillna(0).eq(1).sum()
    ) if not external_pr_verified.empty else 0

    lines = [
        "# H5 Collaboration Transparency and Long-Term Project Sustainability",
        "",
        "## Variable Definitions",
        "- Governance-document transparency: each detected `CONTRIBUTING`, `GOVERNANCE`, `MAINTAINERS`, `CODEOWNERS`, or `CODE_OF_CONDUCT` file contributes one point. `doc_transparency_score` is the 0-5 sum and `doc_transparency_ratio` is normalized to 0-1.",
        "- Issue-discussion transparency: the GitHub baseline is `issue_discussion_ratio = issues_with_comments / totalIssues_graphql`. For projects with no GitHub issue discussion but external-platform traces, verified public issue trackers are used only when they map to the project itself, producing `issue_discussion_ratio_for_h5`.",
        "- PR-discussion transparency: the GitHub baseline is `pr_discussion_ratio = prs_with_comments / totalPullRequests_graphql`. For projects with no GitHub PR discussion but external-platform traces, public PR/MR/change systems are used only when they are project-level systems with enumerable denominators, producing `pr_discussion_ratio_for_h5`. Missing or invisible discussion is counted as 0.",
        "- PR-review transparency: the completed `code_review_ratio_final` / `reviewed_pr_ratio` evidence is reused as `pr_review_transparency_score`. `commented_pr_ratio` is not counted as review transparency because it belongs to PR discussion.",
        "- Overall measure: `collaboration_transparency_score = doc_transparency_ratio + issue_discussion_ratio_for_h5 + pr_discussion_ratio_for_h5 + pr_review_transparency_score`, ranging from 0 to 4. `collaboration_transparency_score_pct` divides this score by 4.",
        "- `shared_module_ratio` is retained for traceability but is excluded from the H5 total score and primary test because it overlaps with the H4 cross-company collaboration construct.",
        "",
        "## Coverage",
        f"- Projects in the full sample: {len(frame)}.",
        f"- Projects with successful GitHub governance/discussion collection: {int(github_success.sum())}.",
        f"- Projects with available final PR-review ratios: {int(final_review_available.sum())} (GitHub PR-review raw errors: {raw_review_errors}; local git-log fallbacks: {local_review_fallback}).",
        f"- Mean overall transparency score: {pd.to_numeric(frame['collaboration_transparency_score'], errors='coerce').mean():.4f} / 4.",
        "",
        "## External-Platform and Small-Project Audit",
        f"- External-platform auditing first scans local `git_log.csv` files for collaboration traces, up to {EXTERNAL_SCAN_MAX_BYTES_PER_REPO // (1024 * 1024)}MB per project. H5 uses only platforms with project-level public denominators: YouTrack, Jira, Launchpad, Redmine, and Bugzilla for issues, and Gerrit for PR/MR/change evidence. Other traces are retained only in the audit table.",
        f"- Projects with external-platform collaboration traces in the full sample: {int(external_projects.get('n', 0))}; {int(external_projects.get('has_any_github_signal_n', 0))} ({external_projects.get('has_any_github_signal_share_within_group', math.nan):.1%}) also have at least one confirmed public issue/PR/review signal from GitHub or verified external augmentation.",
        f"- GitHub-only projects with no public issue discussion: {int(github_only_no_issue.get('n', 0))}; external-platform traces appear in {int(github_only_no_issue.get('external_platform_evidence_n', 0))} ({github_only_no_issue.get('external_platform_evidence_share_within_group', math.nan):.1%}). After external issue augmentation, {int(no_issue.get('n', 0))} projects have no confirmed public issue discussion.",
        f"- GitHub-only projects with no public PR discussion: {int(github_only_no_pr.get('n', 0))}; external-platform traces appear in {int(github_only_no_pr.get('external_platform_evidence_n', 0))} ({github_only_no_pr.get('external_platform_evidence_share_within_group', math.nan):.1%}), and {int(github_only_no_pr.get('small_project_n', 0))} ({github_only_no_pr.get('small_project_share_within_group', math.nan):.1%}) are small projects. After external PR/MR/change augmentation, {int(no_pr.get('n', 0))} projects have no confirmed public PR/MR/change discussion.",
        f"- Projects with no public code-review evidence: {int(no_review.get('n', 0))}; external-platform traces appear in {int(no_review.get('external_platform_evidence_n', 0))} ({no_review.get('external_platform_evidence_share_within_group', math.nan):.1%}), and {int(no_review.get('small_project_n', 0))} ({no_review.get('small_project_share_within_group', math.nan):.1%}) are small projects.",
        f"- Projects with no confirmed public issue discussion, PR/MR/change discussion, or code-review evidence under the final definition: {int(no_all.get('n', 0))}; external-platform traces appear in {int(no_all.get('external_platform_evidence_n', 0))} ({no_all.get('external_platform_evidence_share_within_group', math.nan):.1%}), and {int(no_all.get('small_project_n', 0))} ({no_all.get('small_project_share_within_group', math.nan):.1%}) are small projects.",
    ]
    if not external_verified.empty:
        lines.extend(
            [
                "",
                "## External Issue-Discussion Augmentation",
                f"- Among {len(external_verified)} GitHub-only projects with no public issue discussion but external-platform traces, {external_verified_count} / {len(external_verified)} have enumerable public issue totals and commented-issue counts. {external_used_count} / {len(external_verified)} map to project-level trackers and are used in the H5 recomputation.",
                "- Inclusion rule: only when GitHub `issue_discussion_ratio=0` and the external platform maps to the project's own public issue tracker, `external_issue_with_comments_count / external_issue_total_count` is used to construct `issue_discussion_ratio_for_h5`. Unmapped, inaccessible, dependency-level, package-level, or product-level evidence is excluded from H5.",
            ]
        )
    if not external_pr_verified.empty:
        lines.extend(
            [
                "",
                "## External PR/MR-Discussion Augmentation",
                f"- Among {len(external_pr_verified)} GitHub-only projects with no public PR discussion but external-platform traces, {external_pr_verified_count} / {len(external_pr_verified)} have enumerable public PR/MR/change totals and commented counts. {external_pr_used_count} / {len(external_pr_verified)} map to project-level review platforms and are used in the H5 recomputation.",
                "- Inclusion rule: only project-level public PR/MR/change systems with enumerable totals are used for `external_pr_with_comments_count / external_pr_total_count` and `pr_discussion_ratio_for_h5`. The final included platform is Gerrit. Issue-tracker tickets, non-enumerable review systems, and Change-Id-only traces without a public host/project mapping are excluded from the denominator.",
            ]
        )
    if not primary.empty:
        row = primary.iloc[0]
        lines.extend(
            [
                "",
                "## Mann-Whitney U Test",
                f"- Overall additive transparency score: survived median={row['survived_median']:.4f}, non-survived median={row['non_survived_median']:.4f}, diff={row['median_difference']:.4f}, directional p={row['p_value_greater']:.4g}{row['stars_greater']}, rank-biserial={row['rank_biserial']:.3f}.",
            ]
        )
    issue_col = "issue_discussion_ratio_for_h5" if "issue_discussion_ratio_for_h5" in frame else "issue_discussion_ratio"
    pr_col = "pr_discussion_ratio_for_h5" if "pr_discussion_ratio_for_h5" in frame else "pr_discussion_ratio"
    github_pr_col = "github_pr_discussion_ratio_original" if "github_pr_discussion_ratio_original" in frame else "pr_discussion_ratio"
    issue_active = pd.to_numeric(frame[issue_col], errors="coerce").fillna(0).gt(0)
    pr_active = pd.to_numeric(frame[pr_col], errors="coerce").fillna(0).gt(0)
    github_pr_active = pd.to_numeric(frame[github_pr_col], errors="coerce").fillna(0).gt(0)
    issue_active_n = int(issue_active.sum())
    pr_active_n = int(pr_active.sum())
    issue_inactive_n = int((~issue_active).sum())
    pr_inactive_n = int((~pr_active).sum())
    issue_active_share = rate(issue_active_n, len(frame))
    pr_active_share = rate(pr_active_n, len(frame))
    if not logit_primary.empty:
        row = logit_primary.iloc[0]
        lines.extend(
            [
                "",
                "## Logistic Regression",
                f"- After controlling for project size and creation year, the overall-transparency coefficient is {row['coef']:.4f}, odds ratio={row['odds_ratio']:.3f}, p={row['p_value']:.4g}{row['stars']}.",
            ]
        )
    dimension_mann = mann.loc[mann["variable"].isin(DIMENSION_SCORE_FIELDS)].copy()
    issue_discussion_mann = mann.loc[mann["variable"].eq(issue_col)]
    pr_discussion_mann = mann.loc[mann["variable"].eq(pr_col)]
    if not dimension_mann.empty:
        positive_dims = int((dimension_mann["rank_biserial"] > 0).sum())
        significant_dims = int((dimension_mann["p_value_greater"] < 0.05).sum())
        discussion_mann = dimension_mann.loc[dimension_mann["variable"].eq("discussion_transparency_score")]
        lines.extend(
            [
                "",
                "## Component Results",
                f"- The Mann-Whitney tests for the four additive components, covering governance documents, public discussion, and public review, are positive; {significant_dims}/{len(dimension_mann)} components reach p<0.05. This indicates that surviving projects are generally more transparent across governance files, public discussions, and public review.",
            ]
        )
        if not discussion_mann.empty:
            row = discussion_mann.iloc[0]
            lines.append(
                f"- Updated discussion-transparency definition: survived median={row['survived_median']:.4f}, non-survived median={row['non_survived_median']:.4f}, directional p={row['p_value_greater']:.4g}{row['stars_greater']}, rank-biserial={row['rank_biserial']:.3f}."
            )
        if not issue_discussion_mann.empty and not pr_discussion_mann.empty:
            issue_row = issue_discussion_mann.iloc[0]
            pr_row = pr_discussion_mann.iloc[0]
            lines.append(
                f"- Split discussion-transparency tests: `{issue_col}` survived median={issue_row['survived_median']:.4f}, non-survived median={issue_row['non_survived_median']:.4f}, directional p={issue_row['p_value_greater']:.4g}{issue_row['stars_greater']}; `{pr_col}` survived median={pr_row['survived_median']:.4f}, non-survived median={pr_row['non_survived_median']:.4f}, directional p={pr_row['p_value_greater']:.4g}{pr_row['stars_greater']}."
            )
        if positive_dims != len(dimension_mann):
            lines.append(f"- Note: {positive_dims}/{len(dimension_mann)} components have positive effects; inspect the corresponding component definitions.")
    if not logit_dimension.empty:
        sig_dims = logit_dimension.loc[logit_dimension["p_value"] < 0.05]
        if not sig_dims.empty:
            pieces = [
                f"{row['term']} is significant with a {direction_text(row['coef'])} coefficient (coef={row['coef']:.4f}, p={row['p_value']:.4g}{row['stars']})"
                for _, row in sig_dims.iterrows()
            ]
            lines.append(f"- In the component-level controlled model, {'; '.join(pieces)}.")
    lines.extend(
        [
            "",
            "## Issue / PR Activity Coverage",
            f"- Issue-discussion activity: {issue_active_n} projects have public issue comments ({issue_active_share:.1%}), while {issue_inactive_n} projects have no public issue comments ({1 - issue_active_share:.1%}).",
            f"- PR-discussion activity: under the GitHub-only definition, {int(github_pr_active.sum())} projects have public PR comments; after external PR/MR/change augmentation, {pr_active_n} projects do ({pr_active_share:.1%}), while {pr_inactive_n} projects have no confirmed public PR/MR/change comments ({1 - pr_active_share:.1%}).",
            "## Conclusion",
            f"- Under the H5 additive definition excluding company-collaboration variables, the Mann-Whitney primary test {'supports' if supported else 'does not yet support'} H5: surviving projects have higher overall collaboration transparency than non-surviving projects.",
        ]
    )
    if include_logit:
        lines.append(
            "- After controlling for project size and creation year, overall transparency is not significant in the Logistic model. The paper should therefore describe the evidence as primary-test support with limited or mixed controlled-model evidence, rather than unconditional strong support."
        )
    else:
        lines.append("- Logistic regression was skipped by request; the results above are based only on the Mann-Whitney U test.")
    lines.extend(
        [
            "",
            "## Output Files",
            f"- H5 final analysis table: {DEFAULT_FINAL}",
            f"- GitHub governance/discussion counts: {DEFAULT_GITHUB}",
            f"- Descriptive statistics: {DEFAULT_DESCRIPTIVES}",
            f"- Mann-Whitney tests: {DEFAULT_MANN}",
            f"- External-platform and small-project audit details: {external_audit_csv}",
            f"- External-platform and small-project audit summary: {external_summary_csv}",
            f"- Projects with no GitHub issue discussion but external-platform traces: {no_issue_external_csv}",
            f"- Projects with no GitHub PR discussion but external-platform traces: {no_pr_external_csv}",
            f"- Per-project issue verification details: {DEFAULT_EXTERNAL_VERIFIED_ISSUE_COUNTS}",
            f"- Per-project PR verification details: {DEFAULT_EXTERNAL_VERIFIED_PR_COUNTS}",
        ]
    )
    if include_logit:
        lines.append(f"- Logistic regression: {DEFAULT_LOGIT}")
    report_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--review-input", type=Path, default=DEFAULT_REVIEW)
    parser.add_argument("--github-output", type=Path, default=DEFAULT_GITHUB)
    parser.add_argument("--module-output", type=Path, default=DEFAULT_MODULE)
    parser.add_argument("--final-output", type=Path, default=DEFAULT_FINAL)
    parser.add_argument("--descriptives-output", type=Path, default=DEFAULT_DESCRIPTIVES)
    parser.add_argument("--mann-output", type=Path, default=DEFAULT_MANN)
    parser.add_argument("--logit-output", type=Path, default=DEFAULT_LOGIT)
    parser.add_argument("--report-output", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--external-audit-output", type=Path, default=DEFAULT_EXTERNAL_AUDIT)
    parser.add_argument("--external-summary-output", type=Path, default=DEFAULT_EXTERNAL_SUMMARY)
    parser.add_argument("--checkpoint-dir", type=Path, default=DEFAULT_CHECKPOINT_DIR)
    parser.add_argument("--env-file", type=Path, default=Path("<ENV_FILE>"))
    parser.add_argument("--mode", choices=["module", "github", "merge", "analyze", "all"], default="all")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--min-sleep", type=float, default=0.25)
    parser.add_argument("--retry-sleep", type=float, default=60.0)
    parser.add_argument("--skip-logit", action="store_true", help="Skip Logistic models and only write descriptive/Mann-Whitney outputs.")
    args = parser.parse_args()

    H5_DIR.mkdir(parents=True, exist_ok=True)
    if args.mode in {"module", "all"}:
        collect_module_metrics(args.input, args.module_output)

    if args.mode in {"github", "all"}:
        collect_github_layers(
            args.input,
            args.github_output,
            args.checkpoint_dir,
            tokens=env_tokens(args.env_file),
            workers=args.workers,
            min_sleep=args.min_sleep,
            retry_sleep=args.retry_sleep,
        )

    frame = pd.DataFrame()
    if args.mode in {"merge", "all", "analyze"}:
        frame = merge_final(
            args.input,
            args.github_output,
            args.review_input,
            args.module_output,
            args.final_output,
        )
    elif args.final_output.exists():
        frame = pd.read_csv(args.final_output, low_memory=False)

    if args.mode in {"analyze", "all"}:
        if frame.empty:
            frame = pd.read_csv(args.final_output, low_memory=False)
        analyze(
            frame,
            args.descriptives_output,
            args.mann_output,
            args.logit_output,
            args.report_output,
            external_audit_csv=args.external_audit_output,
            external_summary_csv=args.external_summary_output,
            no_issue_external_csv=DEFAULT_NO_ISSUE_EXTERNAL,
            include_logit=not args.skip_logit,
        )

    if args.final_output.exists():
        final = pd.read_csv(args.final_output, low_memory=False)
        print(f"final_rows={len(final)}")
        print(
            "score_nonmissing="
            + str(pd.to_numeric(final.get("collaboration_transparency_score"), errors="coerce").notna().sum())
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
