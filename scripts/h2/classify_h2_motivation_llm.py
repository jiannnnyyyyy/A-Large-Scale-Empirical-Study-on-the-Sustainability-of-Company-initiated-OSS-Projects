#!/usr/bin/env python3
"""LLM-assisted H2 motivation coding.

The output follows the economic, technological, and social taxonomy used in
the paper, with twelve fine-grained subcategories.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import time
import urllib.request
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = REPO_ROOT / "data" / "final_project_table.csv"
DEFAULT_PROMPT = REPO_ROOT / "prompts" / "h2_motivation_classification.md"
DEFAULT_OUTPUT = REPO_ROOT / "results" / "h2" / "h2_llm_motivation_coding.csv"

SUBCATEGORIES = {
    "E1": ("economic", "more_effective_marketing"),
    "E2": ("economic", "benefiting_from_oss_based_business"),
    "E3": ("economic", "customer_acquisition"),
    "E4": ("economic", "cost_reduction"),
    "E5": ("economic", "market_access"),
    "T1": ("technological", "higher_quality_and_availability"),
    "T2": ("technological", "better_access_to_requirement"),
    "T3": ("technological", "driving_innovation"),
    "S1": ("social", "building_credibility_and_trust"),
    "S2": ("social", "larger_labor_pool"),
    "S3": ("social", "improving_reputation"),
    "S4": ("social", "promoting_standardization"),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--prompt", type=Path, default=DEFAULT_PROMPT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--model", default=os.environ.get("LLM_MODEL", "gpt-4o-mini"))
    parser.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"))
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--sleep", type=float, default=0.0)
    parser.add_argument("--dry-run", action="store_true", help="Write prompts without calling the model.")
    return parser.parse_args()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def compact_record(row: dict[str, str]) -> dict[str, Any]:
    fields = [
        "name",
        "repo_full_name",
        "company_name",
        "org_name",
        "mainLanguage",
        "languages",
        "topics",
        "labels",
        "homepage",
        "license",
        "description",
    ]
    record = {field: row.get(field, "") for field in fields if row.get(field, "")}
    if "repo_full_name" not in record and row.get("name"):
        record["repo_full_name"] = row["name"]
    return record


def build_prompt(prompt_spec: str, row: dict[str, str]) -> str:
    return f"{prompt_spec}\n\nProject record:\n{json.dumps(compact_record(row), ensure_ascii=False, indent=2)}"


def call_chat_json(base_url: str, api_key: str, model: str, prompt: str) -> dict[str, Any]:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": "Return valid JSON only."},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0,
        "response_format": {"type": "json_object"},
    }
    request = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        body = json.loads(response.read().decode("utf-8"))
    content = body["choices"][0]["message"]["content"]
    return json.loads(content)


def clamp_confidence(value: Any) -> float:
    try:
        return max(0.0, min(1.0, float(value)))
    except (TypeError, ValueError):
        return 0.0


def normalize_result(data: dict[str, Any]) -> dict[str, Any]:
    code = str(data.get("motivation_subcategory_code", "")).strip().upper()
    if code in SUBCATEGORIES:
        category, subcategory = SUBCATEGORIES[code]
    else:
        category = str(data.get("motivation_category", "")).strip().lower()
        subcategory = str(data.get("motivation_subcategory", "")).strip()
        code = "unknown"
    return {
        "motivation_category": category if category in {"economic", "technological", "social"} else "unknown",
        "motivation_subcategory_code": code,
        "motivation_subcategory": subcategory,
        "confidence": clamp_confidence(data.get("confidence")),
        "evidence": str(data.get("evidence", ""))[:300],
        "raw_response": json.dumps(data, ensure_ascii=False, sort_keys=True),
    }


def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "repo_full_name",
        "company_name",
        "motivation_category",
        "motivation_subcategory_code",
        "motivation_subcategory",
        "confidence",
        "evidence",
        "prompt",
        "raw_response",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    args = parse_args()
    prompt_spec = args.prompt.read_text(encoding="utf-8").strip()
    rows = read_csv(args.input)
    if args.limit:
        rows = rows[: args.limit]
    api_key = os.environ.get(args.api_key_env, "")
    if not args.dry_run and not api_key:
        raise SystemExit(f"Missing API key in {args.api_key_env}; use --dry-run to export prompts only.")

    output_rows: list[dict[str, Any]] = []
    for index, row in enumerate(rows, start=1):
        prompt = build_prompt(prompt_spec, row)
        repo = row.get("repo_full_name") or row.get("name", "")
        if args.dry_run:
            result = {
                "motivation_category": "",
                "motivation_subcategory_code": "",
                "motivation_subcategory": "",
                "confidence": "",
                "evidence": "",
                "raw_response": "",
            }
        else:
            result = normalize_result(call_chat_json(args.base_url, api_key, args.model, prompt))
            if args.sleep:
                time.sleep(args.sleep)
        output_rows.append(
            {
                "repo_full_name": repo,
                "company_name": row.get("company_name", ""),
                "motivation_category": result.get("motivation_category", ""),
                "motivation_subcategory_code": result.get("motivation_subcategory_code", ""),
                "motivation_subcategory": result.get("motivation_subcategory", ""),
                "confidence": result.get("confidence", ""),
                "evidence": result.get("evidence", ""),
                "prompt": prompt if args.dry_run else "",
                "raw_response": result.get("raw_response", ""),
            }
        )
        print(f"[{index}/{len(rows)}] {repo}", flush=True)
    write_rows(args.output, output_rows)
    print(f"Wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
