#!/usr/bin/env python3
"""Collect additional verified external issue/comment ratios for H5.

This script complements the already collected Jira, Launchpad, and GitLab
outputs. It only uses conservative, repo-owned tracker mappings. Rows that
cannot be mapped to a project-level public issue tracker are left out here and
will be recorded as unmapped during integration.
"""

from __future__ import annotations

import csv
import json
import math
import socket
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any


BASE_DIR = Path("<PROJECT_ROOT>/analyse1/H5")
OUTPUT = BASE_DIR / "h5_external_issue_counts_more.csv"

FIELDS = [
    "repo_full_name",
    "platform",
    "tracker_base_url",
    "tracker_project",
    "issue_total_count",
    "issue_with_comments_count",
    "issue_discussion_ratio",
    "counting_method",
    "evidence_source",
    "error",
]


@dataclass(frozen=True)
class Mapping:
    repo_full_name: str
    platform: str
    tracker_base_url: str
    tracker_project: str
    evidence_source: str
    extra: str = ""


YOUTRACK_MAPPINGS = [
    Mapping("kotlin/kotlin", "youtrack", "https://youtrack.jetbrains.com", "KT", "git_log contains many KT-* and YouTrack KT-* issue references"),
    Mapping("jetbrains/mps", "youtrack", "https://youtrack.jetbrains.com", "MPS", "git_log contains MPS-* and YouTrack MPS-* issue references"),
    Mapping("jetbrains/ideavim", "youtrack", "https://youtrack.jetbrains.com", "VIM", "git_log contains VIM-* and YouTrack VIM-* issue references"),
    Mapping("jetbrains/xodus", "youtrack", "https://youtrack.jetbrains.com", "XD", "git_log contains XD-* issue references for Xodus"),
    Mapping("jetbrains/phpstorm-stubs", "youtrack", "https://youtrack.jetbrains.com", "WI", "git_log contains WI-* and YouTrack WI-* issue references"),
    Mapping("jetbrains/commit-status-publisher", "youtrack", "https://youtrack.jetbrains.com", "TW", "git_log contains TW-* TeamCity issue references"),
    Mapping("jetbrains/youtrack-idea-plugin", "youtrack", "https://youtrack.jetbrains.com", "JT", "git_log contains JT-* YouTrack plugin issue references"),
    Mapping("jetbrains/intellij-ipnb", "youtrack", "https://youtrack.jetbrains.com", "PY", "git_log contains PY-* PyCharm/IPNB issue references"),
    Mapping("jetbrains/intellij-plugin-verifier", "youtrack", "https://youtrack.jetbrains.com", "MP", "git_log contains MP-* Plugin Verifier issue references"),
    Mapping("jetbrains/teamcity-vmware-plugin", "youtrack", "https://youtrack.jetbrains.com", "TW", "git_log contains TW-* TeamCity issue references"),
    Mapping("jetbrains/kotlin-eclipse", "youtrack", "https://youtrack.jetbrains.com", "KE", "git_log contains KT-/KE-* Kotlin Eclipse issue references; KE is the project-specific key"),
    Mapping("jetbrains/intellij-coverage", "youtrack", "https://youtrack.jetbrains.com", "IDEA", "git_log contains IDEA-* IntelliJ coverage issue references"),
    Mapping("JetBrains/sbt-structure", "youtrack", "https://youtrack.jetbrains.com", "SCL", "git_log contains SCL-* Scala plugin issue references"),
    Mapping("jetbrains/teamcity-torrent-plugin", "youtrack", "https://youtrack.jetbrains.com", "TW", "git_log contains TW-* TeamCity issue references"),
    Mapping("jetbrains/python-skeletons", "youtrack", "https://youtrack.jetbrains.com", "PY", "git_log contains PY-* PyCharm issue references"),
    Mapping("jetbrains/jps", "youtrack", "https://youtrack.jetbrains.com", "IDEA", "git_log contains IDEA-* IntelliJ/JPS issue references"),
    Mapping("jetbrains/resharperpowertoys", "youtrack", "https://youtrack.jetbrains.com", "RSRP", "git_log contains RSRP-* ReSharper issue references"),
]


YOUTRACK_MULTI_KEY_MAPPINGS = [
    Mapping(
        "JetBrains/intellij-community",
        "youtrack",
        "https://youtrack.jetbrains.com",
        "IDEA;IJPL;KTIJ",
        "intellij-community is a monorepo; git_log is dominated by IDEA/IJPL/KTIJ project-level YouTrack keys",
    ),
    Mapping(
        "JetBrains/fernflower",
        "youtrack",
        "https://youtrack.jetbrains.com",
        "IDEA;IJI",
        "fernflower git_log contains IDEA/IJI IntelliJ issue references",
    ),
]


REDMINE_MAPPINGS = [
    Mapping("ceph/ceph", "redmine", "https://tracker.ceph.com", "ceph", "Ceph docs and git_log point to tracker.ceph.com as project issue tracker"),
    Mapping("pulp/pulp", "redmine", "https://pulp.plan.io", "pulp", "git_log contains pulp.plan.io/issues/* and Pulp issue references"),
]


BUGZILLA_MAPPINGS = [
    Mapping("DPDK/dpdk", "bugzilla", "https://bugs.dpdk.org", "DPDK", "DPDK uses bugs.dpdk.org product=DPDK"),
]


def request_json(
    url: str,
    *,
    method: str = "GET",
    data: dict[str, Any] | None = None,
    timeout: int = 45,
) -> dict[str, Any]:
    body = None
    headers = {
        "Accept": "application/json",
        "User-Agent": "H5-external-issue-count-collector/1.0",
    }
    if data is not None:
        body = json.dumps(data).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=body, headers=headers, method=method)
    last_exc: BaseException | None = None
    for attempt in range(6):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read()
            return json.loads(raw.decode("utf-8"))
        except (
            TimeoutError,
            socket.timeout,
            urllib.error.URLError,
            urllib.error.HTTPError,
            json.JSONDecodeError,
        ) as exc:
            if isinstance(exc, urllib.error.HTTPError) and exc.code not in {400, 429, 500, 502, 503, 504}:
                raise
            last_exc = exc
            time.sleep(1.5 * (attempt + 1))
    assert last_exc is not None
    raise last_exc


def summarize_error(exc: BaseException) -> str:
    if isinstance(exc, urllib.error.HTTPError):
        try:
            body = exc.read(300).decode("utf-8", "replace").replace("\n", " ")
        except Exception:
            body = ""
        return f"HTTP {exc.code} {exc.reason}; {body}".strip()
    if isinstance(exc, urllib.error.URLError):
        return f"{type(exc.reason).__name__ if exc.reason else 'URLError'}:{exc.reason}"
    return f"{type(exc).__name__}:{exc}"


def ratio_text(num: int | float, den: int | float) -> str:
    if den <= 0:
        return ""
    return f"{num / den:.12g}"


def youtrack_count(base_url: str, query: str) -> int:
    url = f"{base_url.rstrip('/')}/api/issuesGetter/count?fields=count"
    last_count = -1
    for attempt in range(8):
        data = request_json(url, method="POST", data={"query": query})
        count = int(data.get("count", -1))
        if count >= 0:
            return count
        last_count = count
        time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"YouTrack count remained {last_count} for query={query!r}")


def collect_youtrack(mapping: Mapping) -> tuple[int, int, str]:
    keys = [key.strip() for key in mapping.tracker_project.split(";") if key.strip()]
    total = 0
    with_comments = 0
    for key in keys:
        total += youtrack_count(mapping.tracker_base_url, f"project: {key}")
        with_comments += youtrack_count(mapping.tracker_base_url, f"project: {key} has: comments")
        time.sleep(0.5)
    method = "youtrack_issuesGetter_count_query_has_comments"
    if len(keys) > 1:
        method += "_multi_project_sum"
    return total, with_comments, method


def redmine_count(mapping: Mapping) -> tuple[int, int, str]:
    base = mapping.tracker_base_url.rstrip("/")
    params_total = urllib.parse.urlencode(
        {
            "project_id": mapping.tracker_project,
            "status_id": "*",
            "limit": "1",
        }
    )
    total_data = request_json(f"{base}/issues.json?{params_total}")
    total = int(total_data.get("total_count", 0))
    params_commented = urllib.parse.urlencode(
        {
            "set_filter": "1",
            "project_id": mapping.tracker_project,
            "status_id": "*",
            "limit": "1",
            "f[]": "notes",
            "op[notes]": "*",
        }
    )
    commented_data = request_json(f"{base}/issues.json?{params_commented}")
    with_comments = int(commented_data.get("total_count", 0))
    return total, with_comments, "redmine_issues_total_count_filter_notes_present"


def bugzilla_issue_ids(mapping: Mapping) -> list[int]:
    base = mapping.tracker_base_url.rstrip("/")
    ids: list[int] = []
    offset = 0
    limit = 500
    while True:
        params = urllib.parse.urlencode(
            {
                "product": mapping.tracker_project,
                "include_fields": "id",
                "limit": str(limit),
                "offset": str(offset),
            }
        )
        data = request_json(f"{base}/rest/bug?{params}")
        bugs = data.get("bugs", [])
        ids.extend(int(bug["id"]) for bug in bugs)
        if len(bugs) < limit:
            break
        offset += len(bugs)
        print(f"  {mapping.repo_full_name}: bugzilla ids {offset}", file=sys.stderr, flush=True)
        time.sleep(0.2)
    return ids


def bugzilla_count(mapping: Mapping) -> tuple[int, int, str]:
    base = mapping.tracker_base_url.rstrip("/")
    ids = bugzilla_issue_ids(mapping)
    with_comments = 0
    for index, bug_id in enumerate(ids, start=1):
        data = request_json(f"{base}/rest/bug/{bug_id}/comment")
        comments = data.get("bugs", {}).get(str(bug_id), {}).get("comments", [])
        # Bugzilla comment 0 is the initial description, so comments > 1 means
        # there is at least one public discussion reply.
        if len(comments) > 1:
            with_comments += 1
        if index % 100 == 0 or index == len(ids):
            print(f"  {mapping.repo_full_name}: comments {index}/{len(ids)}", file=sys.stderr, flush=True)
        time.sleep(0.05)
    return len(ids), with_comments, "bugzilla_rest_bug_list_plus_comment_endpoint_comments_gt_1"


def collect_mapping(mapping: Mapping) -> dict[str, str]:
    row = {
        "repo_full_name": mapping.repo_full_name,
        "platform": mapping.platform,
        "tracker_base_url": mapping.tracker_base_url,
        "tracker_project": mapping.tracker_project,
        "issue_total_count": "",
        "issue_with_comments_count": "",
        "issue_discussion_ratio": "",
        "counting_method": "",
        "evidence_source": mapping.evidence_source,
        "error": "",
    }
    try:
        if mapping.platform == "youtrack":
            total, with_comments, method = collect_youtrack(mapping)
        elif mapping.platform == "redmine":
            total, with_comments, method = redmine_count(mapping)
        elif mapping.platform == "bugzilla":
            total, with_comments, method = bugzilla_count(mapping)
        else:
            raise RuntimeError(f"unsupported_platform:{mapping.platform}")
        row.update(
            {
                "issue_total_count": str(total),
                "issue_with_comments_count": str(with_comments),
                "issue_discussion_ratio": ratio_text(with_comments, total),
                "counting_method": method,
            }
        )
        if total <= 0:
            row["error"] = "verified_tracker_returned_zero_issues"
    except Exception as exc:
        row["error"] = summarize_error(exc)
    return row


def main() -> int:
    mappings = [
        *YOUTRACK_MAPPINGS,
        *YOUTRACK_MULTI_KEY_MAPPINGS,
        *REDMINE_MAPPINGS,
        *BUGZILLA_MAPPINGS,
    ]
    rows: list[dict[str, str]] = []
    for index, mapping in enumerate(mappings, start=1):
        print(f"[{index}/{len(mappings)}] {mapping.repo_full_name} {mapping.platform}:{mapping.tracker_project}", flush=True)
        row = collect_mapping(mapping)
        rows.append(row)
        with OUTPUT.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
