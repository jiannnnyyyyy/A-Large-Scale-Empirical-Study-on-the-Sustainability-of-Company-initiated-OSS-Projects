#!/usr/bin/env python3
"""Run H1 chi-square test from final_main_repo_selected_analyse_format.csv."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

from scipy.stats import chi2_contingency, fisher_exact


PROJECTS_DIR = Path("<PROJECT_ROOT>/analyse1/H1/projectsghs")
DEFAULT_INPUT = PROJECTS_DIR / "final_main_repo_selected_analyse_format.csv"
DEFAULT_CONTINGENCY = PROJECTS_DIR / "h1_contingency_from_analyse_format.csv"
DEFAULT_CHI = PROJECTS_DIR / "h1_chi_square_from_analyse_format.csv"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run H1 chi-square test from the 11-column analysis CSV.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--contingency-output", type=Path, default=DEFAULT_CONTINGENCY)
    parser.add_argument("--chi-output", type=Path, default=DEFAULT_CHI)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    with args.input.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    counts = {(match, status): 0 for match in ("0", "1") for status in ("Inactive", "Active")}
    for row in rows:
        match = (row.get("is_match") or "").strip()
        status = (row.get("status_in_2025") or "").strip()
        if (match, status) not in counts:
            raise ValueError(f"Unexpected is_match/status values: {match!r}, {status!r}")
        counts[(match, status)] += 1

    table = [
        [counts[("0", "Inactive")], counts[("0", "Active")]],
        [counts[("1", "Inactive")], counts[("1", "Active")]],
    ]
    chi2, p_value, dof, expected = chi2_contingency(table)
    odds_ratio, fisher_exact_p = fisher_exact(table)
    cramers_v = math.sqrt(chi2 / len(rows))
    min_expected = min(value for expected_row in expected for value in expected_row)

    with args.contingency_output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["is_match", "Inactive", "Active"])
        writer.writerow([0, *table[0]])
        writer.writerow([1, *table[1]])

    fields = [
        "row_var",
        "col_var",
        "n",
        "chi2",
        "p_value",
        "dof",
        "min_expected",
        "cramers_v",
        "odds_ratio",
        "fisher_exact_p",
        "is_match_0_inactive",
        "is_match_0_active",
        "is_match_1_inactive",
        "is_match_1_active",
    ]
    with args.chi_output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerow(
            {
                "row_var": "is_match",
                "col_var": "status_in_2025_active",
                "n": len(rows),
                "chi2": chi2,
                "p_value": p_value,
                "dof": dof,
                "min_expected": min_expected,
                "cramers_v": cramers_v,
                "odds_ratio": odds_ratio,
                "fisher_exact_p": fisher_exact_p,
                "is_match_0_inactive": table[0][0],
                "is_match_0_active": table[0][1],
                "is_match_1_inactive": table[1][0],
                "is_match_1_active": table[1][1],
            }
        )

    print(f"rows={len(rows)}")
    print(f"contingency={table}")
    print(f"chi2={chi2}")
    print(f"p_value={p_value}")
    print(f"cramers_v={cramers_v}")
    print(f"odds_ratio={odds_ratio}")
    print(f"written={args.contingency_output}")
    print(f"written={args.chi_output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
