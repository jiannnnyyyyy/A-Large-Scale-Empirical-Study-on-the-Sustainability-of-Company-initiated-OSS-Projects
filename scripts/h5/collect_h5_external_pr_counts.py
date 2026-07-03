#!/usr/bin/env python3
"""Collect verified external PR/MR/change discussion ratios for H5.

The target population is GitHub-no-public-PR-discussion projects with external
platform traces. Only project-level, publicly enumerable review/change systems
are counted. Trace-only evidence is retained during integration but is not used
as a denominator.
"""

from __future__ import annotations

import csv
import json
import math
import socket
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any


BASE_DIR = Path("<PROJECT_ROOT>/analyse1/H5")
OUTPUT = BASE_DIR / "h5_external_pr_counts_gerrit.csv"

FIELDS = [
    "repo_full_name",
    "platform",
    "review_base_url",
    "review_project",
    "pr_total_count",
    "pr_with_comments_count",
    "pr_discussion_ratio",
    "counting_method",
    "evidence_source",
    "error",
]


@dataclass(frozen=True)
class Mapping:
    repo_full_name: str
    base_url: str
    project: str
    evidence_source: str


MAPPINGS = [
    Mapping(
        "google/skia-buildbot",
        "https://skia-review.googlesource.com",
        "buildbot",
        "git_log contains many Reviewed-on URLs under skia-review.googlesource.com/c/buildbot/+/<change>",
    ),
    Mapping(
        "google/tink",
        "https://android-review.googlesource.com",
        "platform/external/tink",
        "git_log contains Android Gerrit references and project maps to platform/external/tink",
    ),
    Mapping(
        "chromium/chromium",
        "https://chromium-review.googlesource.com",
        "chromium/src",
        "Chromium public Gerrit project chromium/src is the project-level external review system",
    ),
]


def request_json(url: str, timeout: int = 45) -> list[dict[str, Any]]:
    req = urllib.request.Request(url, headers={"User-Agent": "H5-external-pr-gerrit-counter/1.0"})
    last_exc: BaseException | None = None
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read().decode("utf-8", "replace")
            if raw.startswith(")]}'"):
                raw = raw.split("\n", 1)[1]
            return json.loads(raw)
        except (
            TimeoutError,
            socket.timeout,
            urllib.error.URLError,
            urllib.error.HTTPError,
            json.JSONDecodeError,
        ) as exc:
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


def count_gerrit(mapping: Mapping) -> tuple[int, int]:
    total = 0
    with_comments = 0
    start = 0
    page_size = 500
    query = f"project:{mapping.project}"
    while True:
        params = urllib.parse.urlencode({"q": query, "n": str(page_size), "S": str(start)})
        data = request_json(f"{mapping.base_url.rstrip('/')}/changes/?{params}")
        if not data:
            break
        total += len(data)
        with_comments += sum(1 for change in data if int(change.get("total_comment_count") or 0) > 0)
        more = bool(data[-1].get("_more_changes"))
        if total % 5000 == 0 or not more:
            print(f"{mapping.repo_full_name}: scanned {total}, with_comments={with_comments}", flush=True)
        if not more:
            break
        start += len(data)
        time.sleep(0.05)
    return total, with_comments


def collect(mapping: Mapping) -> dict[str, str]:
    row = {
        "repo_full_name": mapping.repo_full_name,
        "platform": "gerrit",
        "review_base_url": mapping.base_url,
        "review_project": mapping.project,
        "pr_total_count": "",
        "pr_with_comments_count": "",
        "pr_discussion_ratio": "",
        "counting_method": "gerrit_changes_total_comment_count_gt_0",
        "evidence_source": mapping.evidence_source,
        "error": "",
    }
    try:
        total, with_comments = count_gerrit(mapping)
        row["pr_total_count"] = str(total)
        row["pr_with_comments_count"] = str(with_comments)
        row["pr_discussion_ratio"] = "" if total <= 0 else f"{with_comments / total:.12g}"
        if total <= 0:
            row["error"] = "verified_gerrit_project_returned_zero_changes"
    except Exception as exc:
        row["error"] = summarize_error(exc)
    return row


def main() -> int:
    rows: list[dict[str, str]] = []
    for index, mapping in enumerate(MAPPINGS, start=1):
        print(f"[{index}/{len(MAPPINGS)}] {mapping.repo_full_name} {mapping.base_url} {mapping.project}", flush=True)
        row = collect(mapping)
        rows.append(row)
        with OUTPUT.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
