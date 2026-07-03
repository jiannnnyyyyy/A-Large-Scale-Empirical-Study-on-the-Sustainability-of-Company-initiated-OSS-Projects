#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Collect H5 collaboration-transparency data.

The script has two independent parts:
1. Local module-sharing metrics from each project's ``merged_all.csv``.
2. GitHub GraphQL code-review metrics for pull requests.

H5 now uses code-review transparency only:
``prs_with_review`` and ``reviewed_pr_ratio = prs_with_review / totalPullRequests``.
Other earlier transparency variables are intentionally left blank in merged
project-level outputs.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import http.client
import json
import math
import os
import socket
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pandas as pd


PROJECT_ROOT = Path("<PROJECT_ROOT>")
DEFAULT_INPUT = PROJECT_ROOT / "analyse1/H2/2/survival_h2/h2_survival_project_sample_model.csv"
DEFAULT_OUTDIR = PROJECT_ROOT / "analyse1/H5"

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

GOVERNANCE_PATHS = {
    "has_contributing": [
        "CONTRIBUTING",
        "CONTRIBUTING.md",
        ".github/CONTRIBUTING.md",
        "docs/CONTRIBUTING.md",
    ],
    "has_governance": [
        "GOVERNANCE",
        "GOVERNANCE.md",
        ".github/GOVERNANCE.md",
        "docs/GOVERNANCE.md",
    ],
    "has_maintainers": [
        "MAINTAINERS",
        "MAINTAINERS.md",
        ".github/MAINTAINERS.md",
        "docs/MAINTAINERS.md",
    ],
    "has_codeowners": [
        "CODEOWNERS",
        ".github/CODEOWNERS",
        "docs/CODEOWNERS",
    ],
    "has_code_of_conduct": [
        "CODE_OF_CONDUCT",
        "CODE_OF_CONDUCT.md",
        ".github/CODE_OF_CONDUCT.md",
        "docs/CODE_OF_CONDUCT.md",
    ],
}

BOT_LOGIN_EXACT = {
    "dependabot",
    "renovate",
    "renovate-bot",
    "github-actions",
    "codecov",
    "coveralls",
    "sonarcloud",
    "codacy-badger",
    "lgtm-com",
    "pre-commit-ci",
}

UNUSED_TRANSPARENCY_FIELDS = [
    "has_issues_enabled",
    "totalIssues_graphql",
    "issues_with_comments",
    "issue_comments_total",
    "prs_with_comments",
    "pr_comments_total",
    "merged_prs",
    "issue_pages_fetched",
    "issue_fetch_complete",
    "issue_discussion_ratio",
    "pr_discussion_ratio",
    "avg_issue_comments",
    "avg_pr_comments",
    "merged_pr_ratio",
    "has_contributing",
    "has_governance",
    "has_maintainers",
    "has_codeowners",
    "has_code_of_conduct",
    "doc_transparency_score",
]

CODE_REVIEW_FIELDS = [
    "totalPullRequests_graphql",
    "prs_with_review",
    "reviewed_pr_ratio",
    "prs_with_human_review",
    "human_reviewed_pr_ratio",
    "bot_only_reviewed_prs",
    "mixed_human_bot_reviewed_prs",
    "unknown_author_reviewed_prs",
    "review_data_available",
    "review_count_method",
    "prs_without_review",
    "review_count_warning",
    "pr_pages_fetched",
    "pr_fetch_complete",
    "checkpoint_used",
    "pr_page_size",
    "review_authors_per_pr",
    "review_nodes_observed",
    "review_detail_limited_prs",
    "review_author_pages_fetched",
    "review_author_extra_pages_fetched",
    "review_author_fetch_complete",
    "unknown_author_reviews",
    "bot_sample_pages_fetched",
    "bot_sample_complete",
    "bot_reviewers",
    "bot_reviewer_count",
    "bot_review_count",
    "bot_reviewed_prs",
    "bot_reviewer_counts_json",
    "bot_reviewer_reasons_json",
]


def normalize_company_group(value: Any) -> str:
    if value is None or pd.isna(value):
        return VOLUNTEER_GROUP
    text = str(value).strip().lower()
    return VOLUNTEER_GROUP if text in NON_COMPANY_MARKERS else text


def first_module(path_value: Any) -> str:
    if path_value is None or pd.isna(path_value):
        return "/"
    text = str(path_value).strip().replace("\\", "/")
    if not text:
        return "/"
    text = text[1:] if text.startswith("/") else text
    if "/" not in text:
        return "/"
    module = text.split("/", 1)[0].strip()
    return module or "/"


def module_sharing_metrics_from_frame(frame: pd.DataFrame) -> dict[str, Any]:
    module_groups: dict[str, set[str]] = {}
    for row in frame[["mailcompany", "file_path"]].itertuples(index=False):
        group = normalize_company_group(row.mailcompany)
        module = first_module(row.file_path)
        module_groups.setdefault(module, set()).add(group)

    company_module_count = len(module_groups)
    shared_module_count = sum(1 for groups in module_groups.values() if len(groups) >= 2)
    ratio = shared_module_count / company_module_count if company_module_count else math.nan

    return {
        "company_module_count": company_module_count,
        "shared_module_count": shared_module_count,
        "shared_module_ratio": ratio,
        "module_company_groups": {k: sorted(v) for k, v in sorted(module_groups.items())},
    }


def module_sharing_metrics_from_csv(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {
            "company_module_count": math.nan,
            "shared_module_count": math.nan,
            "shared_module_ratio": math.nan,
            "module_company_groups": {},
            "module_metrics_error": "missing_merged_all",
        }

    module_groups: dict[str, set[str]] = {}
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
            metrics = module_sharing_metrics_from_frame(chunk)
            for module, groups in metrics["module_company_groups"].items():
                module_groups.setdefault(module, set()).update(groups)
    except Exception as exc:
        return {
            "company_module_count": math.nan,
            "shared_module_count": math.nan,
            "shared_module_ratio": math.nan,
            "module_company_groups": {},
            "module_metrics_error": f"read_error:{type(exc).__name__}",
        }

    company_module_count = len(module_groups)
    shared_module_count = sum(1 for groups in module_groups.values() if len(groups) >= 2)
    ratio = shared_module_count / company_module_count if company_module_count else math.nan
    return {
        "company_module_count": company_module_count,
        "shared_module_count": shared_module_count,
        "shared_module_ratio": ratio,
        "module_company_groups": {k: sorted(v) for k, v in sorted(module_groups.items())},
        "module_metrics_error": "",
    }


def merged_all_from_metrics_path(metrics_path: Any) -> Path | None:
    if metrics_path is None or pd.isna(metrics_path):
        return None
    return Path(str(metrics_path)).parent / "merged_all.csv"


def parse_repo_full_name(value: str) -> tuple[str, str]:
    owner, name = value.strip().split("/", 1)
    return owner, name


def is_blank(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    return str(value).strip() == ""


def parse_int(value: Any, default: int = 0) -> int:
    if is_blank(value):
        return default
    try:
        return int(float(str(value)))
    except (TypeError, ValueError):
        return default


def parse_float(value: Any) -> float:
    if is_blank(value):
        return math.nan
    try:
        return float(str(value))
    except (TypeError, ValueError):
        return math.nan


def is_likely_bot_reviewer(login: Any, actor_type: Any) -> tuple[bool, str]:
    """Return whether a review author is likely a bot, with the rule used."""
    if is_blank(login):
        return False, ""
    login_text = str(login).strip()
    lower = login_text.lower()
    if str(actor_type or "") == "Bot":
        return True, "graphql_actor_type_bot"
    if "[bot]" in lower:
        return True, "login_contains_[bot]"
    if lower in BOT_LOGIN_EXACT:
        return True, "known_bot_login"
    if lower.endswith("-bot") or lower.endswith("_bot"):
        return True, "bot_suffix"
    return False, ""


def add_review_author_nodes_to_summary(review_nodes: list[dict[str, Any]], summary: dict[str, Any]) -> None:
    """Update per-PR review author summary with human/bot/unknown reviewer evidence."""
    bot_reviewer_counts = summary.setdefault("bot_reviewer_counts", Counter())
    bot_reviewer_reasons = summary.setdefault("bot_reviewer_reasons", defaultdict(set))
    for review in review_nodes:
        author = (review or {}).get("author")
        if not author or is_blank(author.get("login")):
            summary["unknown_author_reviews"] = parse_int(summary.get("unknown_author_reviews"), default=0) + 1
            continue
        login = str(author.get("login")).strip()
        actor_type = author.get("__typename")
        is_bot, reason = is_likely_bot_reviewer(login, actor_type)
        if is_bot:
            summary["has_bot"] = True
            bot_reviewer_counts[login] = parse_int(bot_reviewer_counts.get(login), default=0) + 1
            reasons = bot_reviewer_reasons.setdefault(login, set())
            reasons.add(reason)
        else:
            summary["has_human"] = True


def load_existing_csv(path: Path, key: str = "repo_full_name") -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        return {row[key]: row for row in csv.DictReader(fh) if row.get(key)}


def write_rows(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows and fieldnames is None:
        return
    if fieldnames is None:
        fieldnames = []
        for row in rows:
            for key in row:
                if key not in fieldnames:
                    fieldnames.append(key)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    tmp_path.replace(path)


def safe_repo_filename(repo_full_name: str) -> str:
    return repo_full_name.replace("/", "__").replace("\\", "__")


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, sort_keys=True)
    tmp_path.replace(path)


def load_json_file(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        with path.open("r", encoding="utf-8") as fh:
            payload = json.load(fh)
    except (OSError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def build_repo_rows(input_csv: Path) -> list[dict[str, Any]]:
    raw = pd.read_csv(input_csv)
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for row in raw.to_dict("records"):
        repo = str(row.get("repo_full_name", "")).strip()
        if not repo or repo in seen:
            continue
        seen.add(repo)
        metrics_path = row.get("metrics_path")
        merged_path = merged_all_from_metrics_path(metrics_path)
        rows.append(
            {
                "repo_full_name": repo,
                "repo_url": row.get("repo_url", ""),
                "metrics_path": metrics_path,
                "merged_all_path": str(merged_path) if merged_path else "",
            }
        )
    return rows


def collect_module_metrics(input_csv: Path, output_csv: Path) -> None:
    existing = load_existing_csv(output_csv) if output_csv.exists() else {}
    out_rows: list[dict[str, Any]] = list(existing.values())
    done = set(existing)
    for row in build_repo_rows(input_csv):
        if row["repo_full_name"] in done:
            continue
        merged_path = Path(row["merged_all_path"]) if row["merged_all_path"] else Path()
        metrics = module_sharing_metrics_from_csv(merged_path)
        out_rows.append(
            {
                **row,
                "company_module_count": metrics["company_module_count"],
                "shared_module_count": metrics["shared_module_count"],
                "shared_module_ratio": metrics["shared_module_ratio"],
                "module_metrics_error": metrics.get("module_metrics_error", ""),
            }
        )
        write_rows(output_csv, out_rows)


class GitHubGraphQLClient:
    def __init__(self, token: str, min_sleep: float = 0.7, retry_sleep: float = 60.0):
        self.token = token
        self.min_sleep = min_sleep
        self.retry_sleep = retry_sleep
        self.endpoint = "https://api.github.com/graphql"

    def query(self, query: str, variables: dict[str, Any]) -> dict[str, Any]:
        payload = json.dumps({"query": query, "variables": variables}).encode("utf-8")
        request = urllib.request.Request(
            self.endpoint,
            data=payload,
            headers={
                "Authorization": f"Bearer {self.token}",
                "Content-Type": "application/json",
                "Accept": "application/vnd.github+json",
            },
            method="POST",
        )
        transient_attempts = 0
        while True:
            try:
                with urllib.request.urlopen(request, timeout=60) as response:
                    time.sleep(self.min_sleep)
                    body = json.loads(response.read().decode("utf-8"))
                    if body.get("errors"):
                        messages = "; ".join(str(e.get("message", e)) for e in body["errors"])
                        if "rate limit" in messages.lower():
                            time.sleep(self.retry_sleep)
                            continue
                        raise RuntimeError(messages)
                    return body["data"]
            except urllib.error.HTTPError as exc:
                if exc.code in {403, 429, 502, 503, 504}:
                    time.sleep(self.retry_sleep)
                    continue
                raise
            except (
                TimeoutError,
                ConnectionResetError,
                http.client.IncompleteRead,
                http.client.RemoteDisconnected,
                socket.timeout,
                urllib.error.URLError,
            ) as exc:
                transient_attempts += 1
                if transient_attempts > 5:
                    raise
                print(
                    f"[github] transient network error {type(exc).__name__}; "
                    f"retry {transient_attempts}/5 after {self.retry_sleep:.0f}s",
                    file=sys.stderr,
                    flush=True,
                )
                time.sleep(self.retry_sleep)
                continue


GOVERNANCE_QUERY = """
query(
  $owner: String!, $name: String!,
  $expr0: String!, $expr1: String!, $expr2: String!, $expr3: String!,
  $expr4: String!, $expr5: String!, $expr6: String!, $expr7: String!,
  $expr8: String!, $expr9: String!, $expr10: String!, $expr11: String!,
  $expr12: String!, $expr13: String!, $expr14: String!, $expr15: String!,
  $expr16: String!, $expr17: String!
) {
  repository(owner: $owner, name: $name) {
    defaultBranchRef { name }
    path0: object(expression: $expr0) { __typename }
    path1: object(expression: $expr1) { __typename }
    path2: object(expression: $expr2) { __typename }
    path3: object(expression: $expr3) { __typename }
    path4: object(expression: $expr4) { __typename }
    path5: object(expression: $expr5) { __typename }
    path6: object(expression: $expr6) { __typename }
    path7: object(expression: $expr7) { __typename }
    path8: object(expression: $expr8) { __typename }
    path9: object(expression: $expr9) { __typename }
    path10: object(expression: $expr10) { __typename }
    path11: object(expression: $expr11) { __typename }
    path12: object(expression: $expr12) { __typename }
    path13: object(expression: $expr13) { __typename }
    path14: object(expression: $expr14) { __typename }
    path15: object(expression: $expr15) { __typename }
    path16: object(expression: $expr16) { __typename }
    path17: object(expression: $expr17) { __typename }
  }
}
"""


def governance_exprs() -> tuple[list[str], list[tuple[str, int]]]:
    exprs: list[str] = []
    mapping: list[tuple[str, int]] = []
    for flag, paths in GOVERNANCE_PATHS.items():
        for path in paths:
            mapping.append((flag, len(exprs)))
            exprs.append(f"HEAD:{path}")
    return exprs, mapping


def collect_governance_flags(client: GitHubGraphQLClient, owner: str, name: str) -> dict[str, Any]:
    exprs, mapping = governance_exprs()
    variables = {"owner": owner, "name": name}
    for i, expr in enumerate(exprs):
        variables[f"expr{i}"] = expr
    data = client.query(GOVERNANCE_QUERY, variables)
    repo = data.get("repository")
    if repo is None:
        raise RuntimeError("repository_not_found")
    out = {flag: 0 for flag in GOVERNANCE_PATHS}
    for flag, idx in mapping:
        if repo.get(f"path{idx}") is not None:
            out[flag] = 1
    out["doc_transparency_score"] = sum(out.values()) / len(GOVERNANCE_PATHS)
    return out


PRS_QUERY = """
query($owner: String!, $name: String!, $after: String, $prFirst: Int!, $reviewFirst: Int!) {
  repository(owner: $owner, name: $name) {
    pullRequests(first: $prFirst, after: $after, orderBy: {field: CREATED_AT, direction: ASC}) {
      totalCount
      pageInfo { hasNextPage endCursor }
      nodes {
        number
        reviews(first: $reviewFirst) {
          totalCount
          pageInfo { hasNextPage endCursor }
          nodes {
            author {
              __typename
              login
            }
          }
        }
      }
    }
  }
}
"""


PR_REVIEWS_QUERY = """
query($owner: String!, $name: String!, $number: Int!, $after: String, $reviewFirst: Int!) {
  repository(owner: $owner, name: $name) {
    pullRequest(number: $number) {
      reviews(first: $reviewFirst, after: $after) {
        totalCount
        pageInfo { hasNextPage endCursor }
        nodes {
          author {
            __typename
            login
          }
        }
      }
    }
  }
}
"""


FAST_REVIEW_COUNTS_QUERY = """
query($owner: String!, $name: String!, $withoutReviews: String!) {
  repository(owner: $owner, name: $name) {
    pullRequests { totalCount }
  }
  prsWithoutReviews: search(query: $withoutReviews, type: ISSUE, first: 1) {
    issueCount
  }
}
"""


BOT_REVIEWER_SAMPLE_QUERY = """
query($owner: String!, $name: String!, $after: String, $prFirst: Int!, $reviewFirst: Int!) {
  repository(owner: $owner, name: $name) {
    pullRequests(first: $prFirst, after: $after, orderBy: {field: UPDATED_AT, direction: DESC}) {
      totalCount
      pageInfo { hasNextPage endCursor }
      nodes {
        reviews(first: $reviewFirst) {
          totalCount
          nodes {
            author {
              __typename
              login
            }
          }
        }
      }
    }
  }
}
"""


SEARCH_COUNTS_QUERY = """
query(
  $owner: String!,
  $name: String!,
  $issueWithComments: String!,
  $prWithComments: String!,
  $mergedPrs: String!
) {
  repository(owner: $owner, name: $name) {
    hasIssuesEnabled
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
}
"""


def collect_search_counts(client: GitHubGraphQLClient, owner: str, name: str) -> dict[str, Any]:
    repo = f"{owner}/{name}"
    data = client.query(
        SEARCH_COUNTS_QUERY,
        {
            "owner": owner,
            "name": name,
            "issueWithComments": f"repo:{repo} is:issue comments:>0",
            "prWithComments": f"repo:{repo} is:pr comments:>0",
            "mergedPrs": f"repo:{repo} is:pr is:merged",
        },
    )
    repository = data.get("repository")
    if repository is None:
        raise RuntimeError("repository_not_found")
    return {
        "has_issues_enabled": repository.get("hasIssuesEnabled"),
        "totalIssues_graphql": int(repository["issues"]["totalCount"]),
        "issues_with_comments": int(data["issuesWithComments"]["issueCount"]),
        "totalPullRequests_graphql": int(repository["pullRequests"]["totalCount"]),
        "prs_with_comments": int(data["prsWithComments"]["issueCount"]),
        "merged_prs": int(data["mergedPrs"]["issueCount"]),
        "issue_fetch_complete": 1,
    }


def collect_pr_counts(
    client: GitHubGraphQLClient,
    owner: str,
    name: str,
    max_pages: int | None,
    pr_page_size: int,
    review_authors_per_pr: int,
    checkpoint_path: Path | None = None,
) -> dict[str, Any]:
    after = None
    pages = 0
    total = 0
    with_review = 0
    review_nodes_observed = 0
    review_detail_limited_prs = 0
    bot_reviewed_prs = 0
    bot_reviewer_counts: Counter[str] = Counter()
    bot_reviewer_reasons: dict[str, set[str]] = defaultdict(set)
    fetch_complete = True
    checkpoint_used = 0

    if checkpoint_path is not None:
        state = load_json_file(checkpoint_path)
        if (
            state.get("owner") == owner
            and state.get("name") == name
            and parse_int(state.get("pr_page_size"), default=0) == pr_page_size
            and parse_int(state.get("review_authors_per_pr"), default=0) == review_authors_per_pr
        ):
            after = state.get("after") or None
            pages = parse_int(state.get("pages"), default=0)
            total = parse_int(state.get("total"), default=0)
            with_review = parse_int(state.get("with_review"), default=0)
            review_nodes_observed = parse_int(state.get("review_nodes_observed"), default=0)
            review_detail_limited_prs = parse_int(state.get("review_detail_limited_prs"), default=0)
            bot_reviewed_prs = parse_int(state.get("bot_reviewed_prs"), default=0)
            bot_reviewer_counts = Counter(
                {str(k): parse_int(v, default=0) for k, v in (state.get("bot_reviewer_counts") or {}).items()}
            )
            bot_reviewer_reasons = defaultdict(
                set,
                {
                    str(k): set(v if isinstance(v, list) else [])
                    for k, v in (state.get("bot_reviewer_reasons") or {}).items()
                },
            )
            checkpoint_used = 1
            print(
                f"[github] resume {owner}/{name} from checkpoint pages={pages} "
                f"reviewed_prs_seen={with_review}/{total}",
                file=sys.stderr,
                flush=True,
            )

    while True:
        data = client.query(
            PRS_QUERY,
            {
                "owner": owner,
                "name": name,
                "after": after,
                "prFirst": pr_page_size,
                "reviewFirst": review_authors_per_pr,
            },
        )
        repo = data.get("repository")
        if repo is None:
            raise RuntimeError("repository_not_found")
        pulls = repo["pullRequests"]
        total = pulls["totalCount"]
        for node in pulls["nodes"] or []:
            reviews = node["reviews"]
            review_count = int(reviews["totalCount"])
            with_review += int(review_count > 0)
            review_nodes = reviews.get("nodes") or []
            review_nodes_observed += len(review_nodes)
            if review_count > len(review_nodes):
                review_detail_limited_prs += 1

            pr_has_bot_review = False
            for review in review_nodes:
                author = (review or {}).get("author") or {}
                login = author.get("login")
                actor_type = author.get("__typename")
                is_bot, reason = is_likely_bot_reviewer(login, actor_type)
                if is_bot:
                    login_text = str(login).strip()
                    bot_reviewer_counts[login_text] += 1
                    bot_reviewer_reasons[login_text].add(reason)
                    pr_has_bot_review = True
            bot_reviewed_prs += int(pr_has_bot_review)
        pages += 1
        if pages % 25 == 0:
            print(
                f"[github] {owner}/{name} pages={pages} "
                f"reviewed_prs_seen={with_review}/{total}",
                file=sys.stderr,
                flush=True,
            )
        has_next = bool(pulls["pageInfo"]["hasNextPage"])
        next_after = pulls["pageInfo"]["endCursor"] if has_next else None
        if checkpoint_path is not None:
            write_json_atomic(
                checkpoint_path,
                {
                    "owner": owner,
                    "name": name,
                    "after": next_after,
                    "pages": pages,
                    "total": total,
                    "with_review": with_review,
                    "review_nodes_observed": review_nodes_observed,
                    "review_detail_limited_prs": review_detail_limited_prs,
                    "bot_reviewed_prs": bot_reviewed_prs,
                    "bot_reviewer_counts": dict(bot_reviewer_counts),
                    "bot_reviewer_reasons": {
                        login: sorted(reasons) for login, reasons in bot_reviewer_reasons.items()
                    },
                    "pr_page_size": pr_page_size,
                    "review_authors_per_pr": review_authors_per_pr,
                    "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                },
            )
        if not has_next:
            if checkpoint_path is not None and checkpoint_path.exists():
                checkpoint_path.unlink()
            break
        if max_pages is not None and pages >= max_pages:
            fetch_complete = False
            break
        after = next_after
    reviewed_pr_ratio = with_review / total if total else math.nan
    bot_reviewers = sorted(bot_reviewer_counts)
    return {
        "totalPullRequests_graphql": total,
        "prs_with_review": with_review,
        "reviewed_pr_ratio": reviewed_pr_ratio,
        "pr_pages_fetched": pages,
        "pr_fetch_complete": int(fetch_complete),
        "review_data_available": int(fetch_complete),
        "checkpoint_used": checkpoint_used,
        "pr_page_size": pr_page_size,
        "review_authors_per_pr": review_authors_per_pr,
        "review_nodes_observed": review_nodes_observed,
        "review_detail_limited_prs": review_detail_limited_prs,
        "bot_reviewers": ";".join(bot_reviewers),
        "bot_reviewer_count": len(bot_reviewers),
        "bot_review_count": sum(bot_reviewer_counts.values()),
        "bot_reviewed_prs": bot_reviewed_prs,
        "bot_reviewer_counts_json": json.dumps(dict(sorted(bot_reviewer_counts.items())), ensure_ascii=False),
        "bot_reviewer_reasons_json": json.dumps(
            {login: sorted(reasons) for login, reasons in sorted(bot_reviewer_reasons.items())},
            ensure_ascii=False,
        ),
    }


def collect_remaining_review_author_pages(
    client: GitHubGraphQLClient,
    owner: str,
    name: str,
    pr_number: int,
    after: str | None,
    review_authors_per_pr: int,
    summary: dict[str, Any],
) -> tuple[int, int]:
    """Fetch remaining review-author pages for one PR and update ``summary``."""
    pages = 0
    review_nodes_observed = 0
    while after:
        data = client.query(
            PR_REVIEWS_QUERY,
            {
                "owner": owner,
                "name": name,
                "number": pr_number,
                "after": after,
                "reviewFirst": review_authors_per_pr,
            },
        )
        repo = data.get("repository")
        pull = (repo or {}).get("pullRequest")
        if pull is None:
            raise RuntimeError(f"pull_request_not_found:{owner}/{name}#{pr_number}")
        reviews = pull["reviews"]
        review_nodes = reviews.get("nodes") or []
        add_review_author_nodes_to_summary(review_nodes, summary)
        review_nodes_observed += len(review_nodes)
        pages += 1
        page_info = reviews.get("pageInfo") or {}
        if not page_info.get("hasNextPage"):
            break
        after = page_info.get("endCursor") or None
    return pages, review_nodes_observed


def collect_pr_human_review_counts(
    client: GitHubGraphQLClient,
    owner: str,
    name: str,
    max_pages: int | None,
    pr_page_size: int,
    review_authors_per_pr: int,
    checkpoint_path: Path | None = None,
) -> dict[str, Any]:
    after = None
    pages = 0
    total = 0
    with_review = 0
    human_reviewed_prs = 0
    bot_only_reviewed_prs = 0
    mixed_human_bot_reviewed_prs = 0
    unknown_author_reviewed_prs = 0
    unknown_author_reviews = 0
    review_nodes_observed = 0
    review_detail_limited_prs = 0
    review_author_pages_fetched = 0
    review_author_extra_pages_fetched = 0
    bot_reviewed_prs = 0
    bot_reviewer_counts: Counter[str] = Counter()
    bot_reviewer_reasons: dict[str, set[str]] = defaultdict(set)
    fetch_complete = True
    checkpoint_used = 0

    if checkpoint_path is not None:
        state = load_json_file(checkpoint_path)
        if (
            state.get("method") == "human_strict"
            and state.get("owner") == owner
            and state.get("name") == name
            and parse_int(state.get("pr_page_size"), default=0) == pr_page_size
            and parse_int(state.get("review_authors_per_pr"), default=0) == review_authors_per_pr
        ):
            after = state.get("after") or None
            pages = parse_int(state.get("pages"), default=0)
            total = parse_int(state.get("total"), default=0)
            with_review = parse_int(state.get("with_review"), default=0)
            human_reviewed_prs = parse_int(state.get("human_reviewed_prs"), default=0)
            bot_only_reviewed_prs = parse_int(state.get("bot_only_reviewed_prs"), default=0)
            mixed_human_bot_reviewed_prs = parse_int(
                state.get("mixed_human_bot_reviewed_prs"), default=0
            )
            unknown_author_reviewed_prs = parse_int(
                state.get("unknown_author_reviewed_prs"), default=0
            )
            unknown_author_reviews = parse_int(state.get("unknown_author_reviews"), default=0)
            review_nodes_observed = parse_int(state.get("review_nodes_observed"), default=0)
            review_detail_limited_prs = parse_int(state.get("review_detail_limited_prs"), default=0)
            review_author_pages_fetched = parse_int(
                state.get("review_author_pages_fetched"), default=0
            )
            review_author_extra_pages_fetched = parse_int(
                state.get("review_author_extra_pages_fetched"), default=0
            )
            bot_reviewed_prs = parse_int(state.get("bot_reviewed_prs"), default=0)
            bot_reviewer_counts = Counter(
                {str(k): parse_int(v, default=0) for k, v in (state.get("bot_reviewer_counts") or {}).items()}
            )
            bot_reviewer_reasons = defaultdict(
                set,
                {
                    str(k): set(v if isinstance(v, list) else [])
                    for k, v in (state.get("bot_reviewer_reasons") or {}).items()
                },
            )
            checkpoint_used = 1
            print(
                f"[github-human] resume {owner}/{name} from checkpoint pages={pages} "
                f"human_reviewed={human_reviewed_prs}/{with_review}/{total}",
                file=sys.stderr,
                flush=True,
            )

    while True:
        data = client.query(
            PRS_QUERY,
            {
                "owner": owner,
                "name": name,
                "after": after,
                "prFirst": pr_page_size,
                "reviewFirst": review_authors_per_pr,
            },
        )
        repo = data.get("repository")
        if repo is None:
            raise RuntimeError("repository_not_found")
        pulls = repo["pullRequests"]
        total = pulls["totalCount"]
        for node in pulls["nodes"] or []:
            pr_number = parse_int(node.get("number"), default=0)
            reviews = node["reviews"]
            review_count = int(reviews["totalCount"])
            if review_count <= 0:
                continue

            with_review += 1
            review_author_pages_fetched += 1
            summary: dict[str, Any] = {
                "has_human": False,
                "has_bot": False,
                "unknown_author_reviews": 0,
                "bot_reviewer_counts": bot_reviewer_counts,
                "bot_reviewer_reasons": bot_reviewer_reasons,
            }
            review_nodes = reviews.get("nodes") or []
            add_review_author_nodes_to_summary(review_nodes, summary)
            observed_for_pr = len(review_nodes)
            review_nodes_observed += len(review_nodes)

            page_info = reviews.get("pageInfo") or {}
            if page_info.get("hasNextPage"):
                extra_pages, extra_nodes = collect_remaining_review_author_pages(
                    client,
                    owner,
                    name,
                    pr_number,
                    page_info.get("endCursor") or None,
                    review_authors_per_pr,
                    summary,
                )
                review_author_pages_fetched += extra_pages
                review_author_extra_pages_fetched += extra_pages
                review_nodes_observed += extra_nodes
                observed_for_pr += extra_nodes

            if review_count > observed_for_pr:
                review_detail_limited_prs += 1
            unknown_author_reviews += parse_int(summary.get("unknown_author_reviews"), default=0)
            has_human = bool(summary.get("has_human"))
            has_bot = bool(summary.get("has_bot"))
            human_reviewed_prs += int(has_human)
            bot_reviewed_prs += int(has_bot)
            if has_human and has_bot:
                mixed_human_bot_reviewed_prs += 1
            elif has_bot:
                bot_only_reviewed_prs += 1
            elif not has_human:
                unknown_author_reviewed_prs += 1

        pages += 1
        if pages % 25 == 0:
            print(
                f"[github-human] {owner}/{name} pages={pages} "
                f"human_reviewed={human_reviewed_prs}/{with_review}/{total}",
                file=sys.stderr,
                flush=True,
            )
        has_next = bool(pulls["pageInfo"]["hasNextPage"])
        next_after = pulls["pageInfo"]["endCursor"] if has_next else None
        if checkpoint_path is not None:
            write_json_atomic(
                checkpoint_path,
                {
                    "method": "human_strict",
                    "owner": owner,
                    "name": name,
                    "after": next_after,
                    "pages": pages,
                    "total": total,
                    "with_review": with_review,
                    "human_reviewed_prs": human_reviewed_prs,
                    "bot_only_reviewed_prs": bot_only_reviewed_prs,
                    "mixed_human_bot_reviewed_prs": mixed_human_bot_reviewed_prs,
                    "unknown_author_reviewed_prs": unknown_author_reviewed_prs,
                    "unknown_author_reviews": unknown_author_reviews,
                    "review_nodes_observed": review_nodes_observed,
                    "review_detail_limited_prs": review_detail_limited_prs,
                    "review_author_pages_fetched": review_author_pages_fetched,
                    "review_author_extra_pages_fetched": review_author_extra_pages_fetched,
                    "bot_reviewed_prs": bot_reviewed_prs,
                    "bot_reviewer_counts": dict(bot_reviewer_counts),
                    "bot_reviewer_reasons": {
                        login: sorted(reasons) for login, reasons in bot_reviewer_reasons.items()
                    },
                    "pr_page_size": pr_page_size,
                    "review_authors_per_pr": review_authors_per_pr,
                    "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                },
            )
        if not has_next:
            if checkpoint_path is not None and checkpoint_path.exists():
                checkpoint_path.unlink()
            break
        if max_pages is not None and pages >= max_pages:
            fetch_complete = False
            break
        after = next_after

    bot_reviewers = sorted(bot_reviewer_counts)
    review_count_warning = ""
    if review_detail_limited_prs:
        review_count_warning = f"review_author_detail_limited_prs:{review_detail_limited_prs}"
    return {
        "totalPullRequests_graphql": total,
        "prs_with_review": with_review,
        "reviewed_pr_ratio": with_review / total if total else math.nan,
        "prs_with_human_review": human_reviewed_prs,
        "human_reviewed_pr_ratio": human_reviewed_prs / total if total else math.nan,
        "prs_without_review": max(total - with_review, 0),
        "bot_only_reviewed_prs": bot_only_reviewed_prs,
        "mixed_human_bot_reviewed_prs": mixed_human_bot_reviewed_prs,
        "unknown_author_reviewed_prs": unknown_author_reviewed_prs,
        "pr_pages_fetched": pages,
        "pr_fetch_complete": int(fetch_complete),
        "review_data_available": int(fetch_complete),
        "review_count_method": "page_human_strict",
        "review_count_warning": review_count_warning,
        "checkpoint_used": checkpoint_used,
        "pr_page_size": pr_page_size,
        "review_authors_per_pr": review_authors_per_pr,
        "review_nodes_observed": review_nodes_observed,
        "review_detail_limited_prs": review_detail_limited_prs,
        "review_author_pages_fetched": review_author_pages_fetched,
        "review_author_extra_pages_fetched": review_author_extra_pages_fetched,
        "review_author_fetch_complete": int(fetch_complete and review_detail_limited_prs == 0),
        "unknown_author_reviews": unknown_author_reviews,
        "bot_sample_pages_fetched": 0,
        "bot_sample_complete": 1,
        "bot_reviewers": ";".join(bot_reviewers),
        "bot_reviewer_count": len(bot_reviewers),
        "bot_review_count": sum(bot_reviewer_counts.values()),
        "bot_reviewed_prs": bot_reviewed_prs,
        "bot_reviewer_counts_json": json.dumps(dict(sorted(bot_reviewer_counts.items())), ensure_ascii=False),
        "bot_reviewer_reasons_json": json.dumps(
            {login: sorted(reasons) for login, reasons in sorted(bot_reviewer_reasons.items())},
            ensure_ascii=False,
        ),
    }


def collect_bot_reviewer_sample(
    client: GitHubGraphQLClient,
    owner: str,
    name: str,
    max_pages: int,
    pr_page_size: int,
    review_authors_per_pr: int,
) -> dict[str, Any]:
    after = None
    pages = 0
    review_nodes_observed = 0
    review_detail_limited_prs = 0
    bot_reviewed_prs = 0
    bot_reviewer_counts: Counter[str] = Counter()
    bot_reviewer_reasons: dict[str, set[str]] = defaultdict(set)
    complete = True

    while max_pages > 0:
        data = client.query(
            BOT_REVIEWER_SAMPLE_QUERY,
            {
                "owner": owner,
                "name": name,
                "after": after,
                "prFirst": pr_page_size,
                "reviewFirst": review_authors_per_pr,
            },
        )
        repo = data.get("repository")
        if repo is None:
            raise RuntimeError("repository_not_found")
        pulls = repo["pullRequests"]
        for node in pulls["nodes"] or []:
            reviews = node["reviews"]
            review_count = int(reviews["totalCount"])
            review_nodes = reviews.get("nodes") or []
            review_nodes_observed += len(review_nodes)
            if review_count > len(review_nodes):
                review_detail_limited_prs += 1

            pr_has_bot_review = False
            for review in review_nodes:
                author = (review or {}).get("author") or {}
                login = author.get("login")
                actor_type = author.get("__typename")
                is_bot, reason = is_likely_bot_reviewer(login, actor_type)
                if is_bot:
                    login_text = str(login).strip()
                    bot_reviewer_counts[login_text] += 1
                    bot_reviewer_reasons[login_text].add(reason)
                    pr_has_bot_review = True
            bot_reviewed_prs += int(pr_has_bot_review)

        pages += 1
        has_next = bool(pulls["pageInfo"]["hasNextPage"])
        if not has_next:
            break
        if pages >= max_pages:
            complete = False
            break
        after = pulls["pageInfo"]["endCursor"]

    bot_reviewers = sorted(bot_reviewer_counts)
    return {
        "bot_sample_pages_fetched": pages,
        "bot_sample_complete": int(complete),
        "review_nodes_observed": review_nodes_observed,
        "review_detail_limited_prs": review_detail_limited_prs,
        "bot_reviewers": ";".join(bot_reviewers),
        "bot_reviewer_count": len(bot_reviewers),
        "bot_review_count": sum(bot_reviewer_counts.values()),
        "bot_reviewed_prs": bot_reviewed_prs,
        "bot_reviewer_counts_json": json.dumps(dict(sorted(bot_reviewer_counts.items())), ensure_ascii=False),
        "bot_reviewer_reasons_json": json.dumps(
            {login: sorted(reasons) for login, reasons in sorted(bot_reviewer_reasons.items())},
            ensure_ascii=False,
        ),
    }


def collect_pr_counts_fast(
    client: GitHubGraphQLClient,
    owner: str,
    name: str,
    bot_sample_pages: int,
    pr_page_size: int,
    review_authors_per_pr: int,
) -> dict[str, Any]:
    repo_name = f"{owner}/{name}"
    data = client.query(
        FAST_REVIEW_COUNTS_QUERY,
        {
            "owner": owner,
            "name": name,
            "withoutReviews": f"repo:{repo_name} is:pr review:none",
        },
    )
    repo = data.get("repository")
    if repo is None:
        raise RuntimeError("repository_not_found")

    total = int(repo["pullRequests"]["totalCount"])
    without_review = int(data["prsWithoutReviews"]["issueCount"])
    warning = ""
    if without_review > total:
        warning = f"review_none_count_gt_total:{without_review}>{total}"
        without_review = total
    with_review = max(total - without_review, 0)
    result: dict[str, Any] = {
        "totalPullRequests_graphql": total,
        "prs_without_review": without_review,
        "prs_with_review": with_review,
        "reviewed_pr_ratio": with_review / total if total else math.nan,
        "review_count_method": "search_review_none",
        "review_count_warning": warning,
        "review_data_available": 1,
        "pr_pages_fetched": 0,
        "pr_fetch_complete": 1,
        "checkpoint_used": 0,
        "pr_page_size": pr_page_size,
        "review_authors_per_pr": review_authors_per_pr,
        "review_nodes_observed": 0,
        "review_detail_limited_prs": 0,
        "bot_sample_pages_fetched": 0,
        "bot_sample_complete": 1,
        "bot_reviewers": "",
        "bot_reviewer_count": 0,
        "bot_review_count": 0,
        "bot_reviewed_prs": 0,
        "bot_reviewer_counts_json": "{}",
        "bot_reviewer_reasons_json": "{}",
    }
    if total and bot_sample_pages > 0:
        result.update(
            collect_bot_reviewer_sample(
                client,
                owner,
                name,
                max_pages=bot_sample_pages,
                pr_page_size=pr_page_size,
                review_authors_per_pr=review_authors_per_pr,
            )
        )
    return result


def add_ratios(row: dict[str, Any]) -> dict[str, Any]:
    issues = int(row.get("totalIssues_graphql") or 0)
    prs = int(row.get("totalPullRequests_graphql") or 0)
    row["issue_discussion_ratio"] = (int(row.get("issues_with_comments") or 0) / issues) if issues else math.nan
    row["pr_discussion_ratio"] = (int(row.get("prs_with_comments") or 0) / prs) if prs else math.nan
    row["merged_pr_ratio"] = (int(row.get("merged_prs") or 0) / prs) if prs else math.nan
    return row


def has_review_detail_fields(row: dict[str, Any]) -> bool:
    return not is_blank(row.get("bot_reviewer_counts_json")) and not is_blank(row.get("review_nodes_observed"))


def has_human_review_detail_fields(row: dict[str, Any]) -> bool:
    return not is_blank(row.get("prs_with_human_review")) and not is_blank(
        row.get("review_author_fetch_complete")
    )


def should_skip_github_row(
    row: dict[str, Any],
    refresh_missing_review_details: bool,
    review_count_method: str,
) -> bool:
    if row.get("github_error"):
        return False
    if parse_int(row.get("pr_fetch_complete"), default=1) == 0:
        return False
    if review_count_method == "human_strict" and parse_int(
        row.get("review_author_fetch_complete"), default=1
    ) == 0:
        return False
    if refresh_missing_review_details and not has_review_detail_fields(row):
        return False
    if review_count_method == "human_strict" and not has_human_review_detail_fields(row):
        return False
    return True


def load_review_filter_rows(path: Path | None) -> dict[str, dict[str, Any]]:
    if path is None or not path.exists():
        return {}
    return load_existing_csv(path)


def collect_github_counts(
    input_csv: Path,
    output_csv: Path,
    token: str,
    batch_index: int,
    batch_count: int,
    limit: int | None,
    resume: bool,
    min_sleep: float,
    retry_sleep: float,
    max_pages_per_repo: int | None,
    start: int,
    sort_by_size: bool,
    refresh_missing_review_details: bool,
    pr_page_size: int,
    review_authors_per_pr: int,
    review_count_method: str,
    bot_sample_pages: int,
    checkpoint_dir: Path,
    review_filter_csv: Path | None,
    skip_no_review_projects: bool,
    sort_by_reviewed_size: bool,
) -> None:
    rows = build_repo_rows(input_csv)
    review_filter = load_review_filter_rows(review_filter_csv)
    if sort_by_size:
        project = pd.read_csv(input_csv)
        size_map = {
            str(row["repo_full_name"]): (
                pd.to_numeric(pd.Series([row.get("totalIssues")]), errors="coerce").iloc[0],
                pd.to_numeric(pd.Series([row.get("totalPullRequests")]), errors="coerce").iloc[0],
            )
            for row in project.to_dict("records")
            if row.get("repo_full_name")
        }

        def size_key(row: dict[str, Any]) -> tuple[float, float]:
            issues, prs = size_map.get(row["repo_full_name"], (math.inf, math.inf))
            issues = math.inf if pd.isna(issues) else float(issues)
            prs = math.inf if pd.isna(prs) else float(prs)
            return issues + prs, issues

        rows = sorted(rows, key=size_key)
    if skip_no_review_projects:
        rows = [
            row
            for row in rows
            if parse_int(review_filter.get(row["repo_full_name"], {}).get("prs_with_review"), default=0) > 0
        ]
    if sort_by_reviewed_size:
        def reviewed_size_key(row: dict[str, Any]) -> tuple[int, int, str]:
            filter_row = review_filter.get(row["repo_full_name"], {})
            total_prs = parse_int(filter_row.get("totalPullRequests_graphql"), default=0)
            reviewed_prs = parse_int(filter_row.get("prs_with_review"), default=0)
            return total_prs, reviewed_prs, row["repo_full_name"]

        rows = sorted(rows, key=reviewed_size_key)
    if start:
        rows = rows[start:]
    selected = [row for idx, row in enumerate(rows) if idx % batch_count == batch_index]
    if sort_by_reviewed_size:
        selected = sorted(selected, key=reviewed_size_key)
    if limit is not None:
        selected = selected[:limit]

    existing = load_existing_csv(output_csv) if resume else {}
    out_by_repo = dict(existing)
    done = {
        repo
        for repo, existing_row in existing.items()
        if should_skip_github_row(existing_row, refresh_missing_review_details, review_count_method)
    }
    client = GitHubGraphQLClient(token=token, min_sleep=min_sleep, retry_sleep=retry_sleep)

    for row in selected:
        repo_full_name = row["repo_full_name"]
        if repo_full_name in done:
            continue
        print(f"[batch {batch_index}/{batch_count}] collecting {repo_full_name}", flush=True)
        started = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        result: dict[str, Any] = {
            "repo_full_name": repo_full_name,
            "repo_url": row["repo_url"],
            "batch_index": batch_index,
            "batch_count": batch_count,
            "collected_at": started,
            "github_error": "",
        }
        try:
            owner, name = parse_repo_full_name(repo_full_name)
            if review_count_method == "search":
                result.update(
                    collect_pr_counts_fast(
                        client,
                        owner,
                        name,
                        bot_sample_pages=bot_sample_pages,
                        pr_page_size=pr_page_size,
                        review_authors_per_pr=review_authors_per_pr,
                    )
                )
            else:
                checkpoint_path = (
                    checkpoint_dir
                    / f"batch{batch_index}_of_{batch_count}_{safe_repo_filename(repo_full_name)}.json"
                )
                if review_count_method == "human_strict":
                    result.update(
                        collect_pr_human_review_counts(
                            client,
                            owner,
                            name,
                            max_pages_per_repo,
                            pr_page_size,
                            review_authors_per_pr,
                            checkpoint_path=checkpoint_path,
                        )
                    )
                else:
                    result.update(
                        collect_pr_counts(
                            client,
                            owner,
                            name,
                            max_pages_per_repo,
                            pr_page_size,
                            review_authors_per_pr,
                            checkpoint_path=checkpoint_path,
                        )
                    )
        except Exception as exc:
            result["github_error"] = f"{type(exc).__name__}:{exc}"
        out_by_repo[repo_full_name] = result
        write_rows(output_csv, list(out_by_repo.values()))
        status = "error" if result.get("github_error") else "ok"
        print(
            f"[batch {batch_index}/{batch_count}] {status} {repo_full_name} "
            f"prs={result.get('totalPullRequests_graphql', '')} "
            f"reviewed={result.get('prs_with_review', '')} "
            f"human_reviewed={result.get('prs_with_human_review', '')} "
            f"pages={result.get('pr_pages_fetched', '')}",
            flush=True,
        )


def read_github_batch_rows(paths: list[Path]) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    for path in sorted(paths):
        if path.name.endswith("_core.csv") or not path.exists():
            continue
        with path.open("r", encoding="utf-8-sig", newline="") as fh:
            for row in csv.DictReader(fh):
                repo = row.get("repo_full_name", "").strip()
                if repo:
                    rows[repo] = row
    return rows


def ratio_value(with_review: Any, total_prs: Any) -> float | str:
    total = parse_int(total_prs, default=0)
    if total <= 0:
        return ""
    return parse_int(with_review, default=0) / total


def normalized_code_review_fields(github_row: dict[str, Any] | None) -> dict[str, Any]:
    out = {field: "" for field in UNUSED_TRANSPARENCY_FIELDS + CODE_REVIEW_FIELDS}
    if not github_row:
        out["github_error"] = "missing_github_collection"
        return out

    out["github_error"] = github_row.get("github_error", "")
    out["batch_index"] = github_row.get("batch_index", "")
    out["batch_count"] = github_row.get("batch_count", "")
    out["collected_at"] = github_row.get("collected_at", "")
    for field in CODE_REVIEW_FIELDS:
        out[field] = github_row.get(field, "")

    out["reviewed_pr_ratio"] = ratio_value(
        out.get("prs_with_review"),
        out.get("totalPullRequests_graphql"),
    )
    out["human_reviewed_pr_ratio"] = ratio_value(
        out.get("prs_with_human_review"),
        out.get("totalPullRequests_graphql"),
    )
    if is_blank(out.get("review_data_available")):
        out["review_data_available"] = int(
            not out.get("github_error") and parse_int(out.get("pr_fetch_complete"), default=0) == 1
        )
    return out


def write_github_core_files(paths: list[Path]) -> None:
    core_fields = [
        "repo_full_name",
        "repo_url",
        "batch_index",
        "batch_count",
        "collected_at",
        "github_error",
        *UNUSED_TRANSPARENCY_FIELDS,
        *CODE_REVIEW_FIELDS,
    ]
    for path in sorted(paths):
        if path.name.endswith("_core.csv") or not path.exists():
            continue
        rows = []
        with path.open("r", encoding="utf-8-sig", newline="") as fh:
            for row in csv.DictReader(fh):
                normalized = normalized_code_review_fields(row)
                rows.append(
                    {
                        field: (
                            row.get(field, "")
                            if field in {"repo_full_name", "repo_url", "batch_index", "batch_count", "collected_at"}
                            else normalized.get(field, "")
                        )
                        for field in core_fields
                    }
                )
        core_path = path.with_name(path.stem + "_core.csv")
        write_rows(core_path, rows)


def load_json_dict(value: Any) -> dict[str, Any]:
    if is_blank(value):
        return {}
    try:
        parsed = json.loads(str(value))
    except json.JSONDecodeError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def build_bot_reviewer_rows(project_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    review_counts: Counter[str] = Counter()
    project_counts: Counter[str] = Counter()
    repos_by_login: dict[str, list[str]] = defaultdict(list)
    reasons_by_login: dict[str, set[str]] = defaultdict(set)

    for row in project_rows:
        repo = row.get("repo_full_name", "")
        counts = load_json_dict(row.get("bot_reviewer_counts_json"))
        reasons = load_json_dict(row.get("bot_reviewer_reasons_json"))
        for login, count in counts.items():
            login_text = str(login).strip()
            if not login_text:
                continue
            review_counts[login_text] += parse_int(count, default=0)
            project_counts[login_text] += 1
            repos_by_login[login_text].append(repo)
            reason_values = reasons.get(login_text, [])
            if not isinstance(reason_values, list):
                reason_values = []
            for reason in reason_values:
                reasons_by_login[login_text].add(str(reason))

    out = []
    for login in sorted(review_counts, key=lambda x: (-review_counts[x], x.lower())):
        out.append(
            {
                "reviewer_login": login,
                "review_count": review_counts[login],
                "project_count": project_counts[login],
                "detection_reasons": ";".join(sorted(reasons_by_login[login])),
                "repos": ";".join(sorted(set(repos_by_login[login]))),
            }
        )
    return out


def suspicious_no_review_rows(project_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    suspicious = []
    for row in project_rows:
        github_error = row.get("github_error", "")
        complete = parse_int(row.get("pr_fetch_complete"), default=0)
        total_prs = parse_int(row.get("totalPullRequests_graphql"), default=0)
        prs_with_review = parse_int(row.get("prs_with_review"), default=0)
        if github_error or not complete or total_prs <= 0 or prs_with_review != 0:
            continue
        if total_prs >= 50:
            level = "large_prs_no_public_reviews_50plus"
        elif total_prs >= 10:
            level = "many_prs_no_public_reviews_10plus"
        else:
            level = "has_prs_no_public_reviews"
        suspicious.append(
            {
                "repo_full_name": row.get("repo_full_name", ""),
                "repo_url": row.get("repo_url", ""),
                "totalPullRequests_graphql": total_prs,
                "prs_with_review": prs_with_review,
                "reviewed_pr_ratio": row.get("reviewed_pr_ratio", ""),
                "suspicion_level": level,
                "reason": "GitHub GraphQL reports pull requests but no public PR reviews were observed.",
            }
        )
    return suspicious


def merge_code_review_outputs(
    input_csv: Path,
    github_paths: list[Path],
    project_output: Path,
    suspicious_output: Path,
    bot_reviewers_output: Path,
    write_core_batches: bool,
) -> None:
    github_rows = read_github_batch_rows(github_paths)
    base = pd.read_csv(input_csv, dtype=str, keep_default_na=False)
    project_rows: list[dict[str, Any]] = []
    for row in base.to_dict("records"):
        repo = str(row.get("repo_full_name", "")).strip()
        merged = dict(row)
        merged.update(normalized_code_review_fields(github_rows.get(repo)))
        project_rows.append(merged)

    write_rows(project_output, project_rows)
    write_rows(
        suspicious_output,
        suspicious_no_review_rows(project_rows),
        fieldnames=[
            "repo_full_name",
            "repo_url",
            "totalPullRequests_graphql",
            "prs_with_review",
            "reviewed_pr_ratio",
            "suspicion_level",
            "reason",
        ],
    )
    write_rows(
        bot_reviewers_output,
        build_bot_reviewer_rows(project_rows),
        fieldnames=["reviewer_login", "review_count", "project_count", "detection_reasons", "repos"],
    )
    if write_core_batches:
        write_github_core_files(github_paths)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR)
    parser.add_argument("--module-output", type=Path, default=None)
    parser.add_argument("--github-output", type=Path, default=None)
    parser.add_argument("--checkpoint-dir", type=Path, default=None)
    parser.add_argument("--review-filter-csv", type=Path, default=None)
    parser.add_argument("--project-output", type=Path, default=None)
    parser.add_argument("--suspicious-output", type=Path, default=None)
    parser.add_argument("--bot-reviewers-output", type=Path, default=None)
    parser.add_argument("--github-glob", default="h5_github_transparency_counts_batch*_of_10.csv")
    parser.add_argument("--mode", choices=["module", "github", "both", "merge"], default="both")
    parser.add_argument("--github-token", default=os.environ.get("GITHUB_TOKEN"))
    parser.add_argument("--batch-index", type=int, default=0)
    parser.add_argument("--batch-count", type=int, default=1)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument(
        "--refresh-missing-review-details",
        action="store_true",
        help="Re-query rows that were collected before reviewer/bot detail fields existed.",
    )
    parser.add_argument("--min-sleep", type=float, default=0.7)
    parser.add_argument("--retry-sleep", type=float, default=60.0)
    parser.add_argument("--max-pages-per-repo", type=int, default=None)
    parser.add_argument("--pr-page-size", type=int, default=50)
    parser.add_argument("--review-authors-per-pr", type=int, default=20)
    parser.add_argument(
        "--review-count-method",
        choices=["search", "page", "human_strict"],
        default="page",
        help=(
            "Use search review:none counts, page PR reviews for exact public-review counts, "
            "or human_strict to page review authors and exclude bot-only reviews."
        ),
    )
    parser.add_argument(
        "--bot-sample-pages",
        type=int,
        default=3,
        help="For search mode, sample this many recent PR pages for bot reviewer account discovery.",
    )
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--sort-by-size", action="store_true")
    parser.add_argument(
        "--skip-no-review-projects",
        action="store_true",
        help="Use --review-filter-csv to skip projects whose existing prs_with_review is zero.",
    )
    parser.add_argument(
        "--sort-by-reviewed-size",
        action="store_true",
        help="Use --review-filter-csv totals to run smaller reviewed projects first within each batch.",
    )
    parser.add_argument("--no-core-batches", action="store_true")
    args = parser.parse_args()

    if args.batch_count < 1 or not 0 <= args.batch_index < args.batch_count:
        parser.error("--batch-index must satisfy 0 <= index < batch-count")
    if not 1 <= args.pr_page_size <= 100:
        parser.error("--pr-page-size must be between 1 and 100")
    if not 1 <= args.review_authors_per_pr <= 100:
        parser.error("--review-authors-per-pr must be between 1 and 100")
    if args.bot_sample_pages < 0:
        parser.error("--bot-sample-pages must be >= 0")

    module_output = args.module_output or args.outdir / "h5_module_sharing_metrics.csv"
    if args.github_output is not None:
        github_output = args.github_output
    elif args.review_count_method == "human_strict":
        github_output = args.outdir / f"h5_github_human_review_counts_batch{args.batch_index}_of_{args.batch_count}.csv"
    else:
        github_output = args.outdir / f"h5_github_transparency_counts_batch{args.batch_index}_of_{args.batch_count}.csv"
    checkpoint_dir = args.checkpoint_dir or args.outdir / "github_page_checkpoints"
    review_filter_csv = args.review_filter_csv
    if (args.skip_no_review_projects or args.sort_by_reviewed_size) and review_filter_csv is None:
        review_filter_csv = args.outdir / "h5_project_code_review_transparency.csv"

    if args.mode in {"module", "both"}:
        collect_module_metrics(args.input, module_output)

    if args.mode in {"github", "both"}:
        if not args.github_token:
            print("GITHUB_TOKEN is required for --mode github/both", file=sys.stderr)
            return 2
        collect_github_counts(
            input_csv=args.input,
            output_csv=github_output,
            token=args.github_token,
            batch_index=args.batch_index,
            batch_count=args.batch_count,
            limit=args.limit,
            resume=not args.no_resume,
            min_sleep=args.min_sleep,
            retry_sleep=args.retry_sleep,
            max_pages_per_repo=args.max_pages_per_repo,
            start=args.start,
            sort_by_size=args.sort_by_size,
            refresh_missing_review_details=args.refresh_missing_review_details,
            pr_page_size=args.pr_page_size,
            review_authors_per_pr=args.review_authors_per_pr,
            review_count_method=args.review_count_method,
            bot_sample_pages=args.bot_sample_pages,
            checkpoint_dir=checkpoint_dir,
            review_filter_csv=review_filter_csv,
            skip_no_review_projects=args.skip_no_review_projects,
            sort_by_reviewed_size=args.sort_by_reviewed_size,
        )

    if args.mode == "merge":
        github_paths = sorted(args.outdir.glob(args.github_glob))
        project_output = args.project_output or args.outdir / "h5_project_code_review_transparency.csv"
        suspicious_output = args.suspicious_output or args.outdir / "h5_suspicious_no_code_review_projects.csv"
        bot_reviewers_output = args.bot_reviewers_output or args.outdir / "h5_code_review_bot_reviewers.csv"
        merge_code_review_outputs(
            input_csv=args.input,
            github_paths=github_paths,
            project_output=project_output,
            suspicious_output=suspicious_output,
            bot_reviewers_output=bot_reviewers_output,
            write_core_batches=not args.no_core_batches,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
