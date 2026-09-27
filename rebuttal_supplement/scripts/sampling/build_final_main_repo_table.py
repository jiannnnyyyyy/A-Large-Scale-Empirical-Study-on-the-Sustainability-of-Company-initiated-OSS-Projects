#!/usr/bin/env python3
"""
Build the final main-repository table from the high-confidence selection plus
manual replacements requested after review.

This script is intentionally conservative: existing local rows keep all original
metrics; manually added GitHub repositories get the fields that are available
from local/public metadata and are marked in selection_reason.
"""

from __future__ import annotations

import csv
from pathlib import Path


BASE = Path(__file__).resolve().parent
ANALYSIS = BASE / "main_repo_selected_for_analysis.csv"
SELECTION = BASE / "main_repo_selection.csv"
FINAL = BASE / "final_main_repo.csv"
CHANGES = BASE / "final_main_repo_changes.csv"
SUMMARY = BASE / "final_main_repo_summary.txt"


FIELDNAMES = [
    "company_name",
    "project_group",
    "name",
    "repo_url",
    "project_status",
    "repo_role",
    "selection_type",
    "selection_score",
    "selection_reason",
    "manual_check_required",
    "manual_check_reason",
    "candidate_count_in_group",
    "owner",
    "repo",
    "createdAt",
    "lastCommit",
    "pushedAt",
    "updatedAt",
    "stargazers",
    "forks",
    "contributors",
    "commits",
    "totalIssues",
    "totalPullRequests",
    "mainLanguage",
    "topics",
    "isFork",
    "isArchived",
    "isDisabled",
    "isLocked",
]


def blank_row(company: str, group: str, full_name: str) -> dict[str, str]:
    owner, repo = full_name.split("/", 1)
    row = {field: "" for field in FIELDNAMES}
    row.update(
        {
            "company_name": company,
            "project_group": group,
            "name": full_name,
            "repo_url": f"https://github.com/{full_name}",
            "project_status": "Active",
            "repo_role": "core_impl",
            "selection_type": "manual_replacement_canonical_main_repo",
            "selection_score": "",
            "selection_reason": "Manual replacement of temporary candidate with reviewed canonical/main repository. Metrics are filled only where available from local/public metadata.",
            "manual_check_required": "0",
            "manual_check_reason": "",
            "candidate_count_in_group": "manual_added",
            "owner": owner.lower(),
            "repo": repo.lower(),
            "isFork": "false",
            "isArchived": "false",
            "isDisabled": "false",
            "isLocked": "false",
        }
    )
    return row


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return [dict(r) for r in csv.DictReader(f)]


def write_csv(path: Path, rows: list[dict[str, str]], fields: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def load_selection_by_group() -> dict[str, dict[str, str]]:
    return {r["project_group"]: r for r in read_csv(SELECTION)}


# Public metadata available from GitHub/Ecosyste.ms pages. These values are
# approximate snapshots used to avoid leaving all fields blank when GitHub API is
# rate-limited. Leave unknown fields blank rather than inventing them.
PUBLIC_METADATA = {
    "bazelbuild/bazel": {
        "stargazers": "25000",
        "forks": "4400",
        "totalIssues": "4079",
        "totalPullRequests": "3909",
        "mainLanguage": "Java",
        "topics": "bazel;build-tool;java",
    },
    "chromium/chromium": {
        "stargazers": "23500",
        "forks": "8800",
        "commits": "1738450",
        "mainLanguage": "C++",
        "topics": "browser;chromium",
    },
    "firebase/firebase-js-sdk": {
        "stargazers": "5110",
        "forks": "1009",
        "contributors": "196",
        "commits": "3832",
        "totalIssues": "693",
        "mainLanguage": "TypeScript",
        "topics": "firebase;firebase-auth;firebase-authentication;firebase-cloud-messaging;firebase-database;firebase-db;firebase-messaging;firebase-realtime-database;firebase-storage;javascript;real-time;typescript",
    },
    "grpc/grpc": {
        "mainLanguage": "C++",
        "topics": "grpc;rpc;http2;protobuf",
    },
    "oracle/graal": {
        "mainLanguage": "Java",
        "topics": "graalvm;compiler;runtime;java",
    },
    "centos/duffy": {
        "mainLanguage": "Python",
        "topics": "centos;ci;duffy",
    },
}


REPLACEMENTS = {
    "Google::bazel": ("Google", "bazelbuild/bazel"),
    "Google::chromium": ("Google", "chromium/chromium"),
    "Google::firebase": ("Google", "firebase/firebase-js-sdk"),
    "Google::google-vim-plugins": ("Google", "google/vim-codefmt"),
    "Google::grpc": ("Google", "grpc/grpc"),
    "Google::polymer": ("Google", "polymer/polymer"),
    "JetBrains::kotlin": ("JetBrains", "kotlin/kotlin"),
    "Oracle::graalvm": ("Oracle", "oracle/graal"),
    "RedHat::keycloak": ("RedHat", "keycloak/keycloak"),
    "RedHat::patternfly": ("RedHat", "patternfly/patternfly"),
    "Zend::zendframework": ("Zend", "zendframework/zendframework"),
    "RedHat::centos": ("RedHat", "CentOS/duffy"),
}


KEEP_FROM_REVIEW = {
    "Google::reflectable-dart",
    "Google::uri-dart",
    "Google::vector_math-dart",
    "Google::webdriver-dart",
    "Google::webkit-inspection-protocol-dart",
    "Intel::intel-bigdata",
    "Microsoft::directx-toolkit",
    "Microsoft::msys2",
    "Microsoft::office-addins",
    "Oracle::hudson",
    "RedHat::redhatproductsecurity",
    "Google::built-value-dart",
}


def make_manual_replacement(group: str, company: str, full_name: str) -> dict[str, str]:
    row = blank_row(company, group, full_name)
    meta = PUBLIC_METADATA.get(full_name.lower(), PUBLIC_METADATA.get(full_name, {}))
    for key, value in meta.items():
        row[key] = value
    if full_name.lower() == "firebase/firebase-js-sdk":
        row["repo_role"] = "sdk"
        row["selection_type"] = "manual_replacement_representative_sdk_repo"
        row["selection_reason"] = "Manual replacement: selected Firebase JavaScript SDK as the representative SDK repository rather than firebase-tools CLI."
    elif full_name.lower() == "centos/duffy":
        row["selection_type"] = "manual_replacement_representative_core_repo"
        row["selection_reason"] = "Manual replacement requested by reviewer: CentOS::centos uses CentOS/duffy instead of centos-dockerfiles."
    return row


def main() -> None:
    final_rows = read_csv(ANALYSIS)
    by_group = {r["project_group"]: r for r in final_rows}
    selection_by_group = load_selection_by_group()
    changes: list[dict[str, str]] = []

    # Replace missing-main groups and CentOS with reviewed repositories.
    for group, (company, full_name) in REPLACEMENTS.items():
        old = by_group.get(group) or selection_by_group.get(group)
        new = make_manual_replacement(group, company, full_name)
        by_group[group] = new
        changes.append(
            {
                "change_type": "replace_or_add_main_repo",
                "project_group": group,
                "old_name": old.get("name", "") if old else "",
                "new_name": full_name,
                "reason": new["selection_reason"],
            }
        )

    # Add reviewed manual rows that the user asked to preserve.
    for group in KEEP_FROM_REVIEW:
        if group in by_group:
            continue
        source = selection_by_group.get(group)
        if not source:
            changes.append(
                {
                    "change_type": "missing_requested_keep",
                    "project_group": group,
                    "old_name": "",
                    "new_name": "",
                    "reason": "Requested group not found in selection table.",
                }
            )
            continue
        row = dict(source)
        row["manual_check_required"] = "0"
        row["manual_check_reason"] = ""
        if row["repo_role"] == "unknown":
            row["repo_role"] = "core_impl"
        if row["selection_type"] in {"representative_repo", "representative_component_repo"}:
            row["selection_type"] = "manual_review_keep"
        row["selection_reason"] = "Kept after manual review request."
        by_group[group] = row
        changes.append(
            {
                "change_type": "add_manual_review_keep",
                "project_group": group,
                "old_name": "",
                "new_name": row["name"],
                "reason": "User requested preserving this manual-review project in final table.",
            }
        )

    final_rows = sorted(by_group.values(), key=lambda r: (r["company_name"], r["project_group"], r["name"].lower()))
    write_csv(FINAL, final_rows, FIELDNAMES)
    write_csv(CHANGES, changes, ["change_type", "project_group", "old_name", "new_name", "reason"])

    with SUMMARY.open("w", encoding="utf-8") as f:
        f.write("Final main repository table summary\n")
        f.write("===================================\n\n")
        f.write(f"Base analysis rows: {len(read_csv(ANALYSIS))}\n")
        f.write(f"Final rows: {len(final_rows)}\n")
        f.write(f"Manual replacements/additions: {len(changes)}\n\n")
        f.write(f"Output: {FINAL}\n")
        f.write(f"Changes: {CHANGES}\n")

    print(f"Wrote {FINAL} ({len(final_rows)} rows)")
    print(f"Wrote {CHANGES} ({len(changes)} changes)")
    print(f"Wrote {SUMMARY}")


if __name__ == "__main__":
    main()
