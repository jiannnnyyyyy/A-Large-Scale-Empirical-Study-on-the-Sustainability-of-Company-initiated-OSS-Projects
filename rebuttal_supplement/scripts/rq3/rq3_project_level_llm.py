#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Batch LLM evaluation for project-level RQ3 H1-H5 survival prediction."""

from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import json
import os
from pathlib import Path
import re
import sys
import time
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, average_precision_score, brier_score_loss, roc_auc_score


RQ3_DIR = Path("<PROJECT_ROOT>/analyse1/RQ3")
RQ3_PROJECT_DIR = RQ3_DIR / "1"
if str(RQ3_DIR) not in sys.path:
    sys.path.insert(0, str(RQ3_DIR))

from rq3_llm_predict import api_key_from_env, is_quota_error, safe_error  # noqa: E402


DEFAULT_FEATURES = RQ3_PROJECT_DIR / "rq3_project_level_features.csv"
DEFAULT_ML_PREDICTIONS = RQ3_PROJECT_DIR / "rq3_project_level_oof_predictions.csv"
DEFAULT_PROMPT_SPEC = RQ3_PROJECT_DIR / "rq3_project_level_llm_prompt.md"
DEFAULT_LLM_OUTPUT = RQ3_PROJECT_DIR / "rq3_project_level_llm_sample_deepseek.csv"
DEFAULT_COMPARISON_OUTPUT = RQ3_PROJECT_DIR / "rq3_project_level_llm_comparison_deepseek.csv"
DEFAULT_DRY_RUN_PROMPTS = RQ3_PROJECT_DIR / "rq3_project_level_llm_dry_run_prompts.csv"
DEFAULT_SAMPLE_SOURCE = DEFAULT_LLM_OUTPUT
DEFAULT_DISTRIBUTION_GUIDE_OUTPUT = RQ3_PROJECT_DIR / "rq3_project_level_llm_distribution_guide.md"
DEFAULT_DISTRIBUTION_PROMPT_OUTPUT = RQ3_PROJECT_DIR / "rq3_project_level_llm_distribution_prompt.md"
DEFAULT_DISTRIBUTION_LLM_OUTPUT = RQ3_PROJECT_DIR / "rq3_project_level_llm_distribution_sample_deepseek.csv"
DEFAULT_DISTRIBUTION_COMPARISON_OUTPUT = RQ3_PROJECT_DIR / "rq3_project_level_llm_distribution_comparison_deepseek.csv"
DEFAULT_FEWSHOT_EXAMPLES_OUTPUT = RQ3_PROJECT_DIR / "rq3_project_level_llm_fewshot_examples.csv"
DEFAULT_FEWSHOT_PROMPT_OUTPUT = RQ3_PROJECT_DIR / "rq3_project_level_llm_fewshot_prompt.md"
DEFAULT_FEWSHOT_LLM_OUTPUT = RQ3_PROJECT_DIR / "rq3_project_level_llm_fewshot_sample_deepseek.csv"
DEFAULT_FEWSHOT_COMPARISON_OUTPUT = RQ3_PROJECT_DIR / "rq3_project_level_llm_fewshot_comparison_deepseek.csv"

ID_COLS = {"repo_full_name", "company_name", "category", "survived_2025"}
EXCLUDED_FEATURE_COLS = {"h2_dominance_duration", "h5_shared_module_ratio"}
H3_CATEGORY_PREFIX = "h3_motivation_category__"
H3_SUBCATEGORY_PREFIX = "h3_motivation_subcategory__"
SCORE_KEYS = [
    "h1_domain_fit_score",
    "h2_dominance_risk_score",
    "h3_motivation_score",
    "h4_collaboration_score",
    "h5_transparency_score",
    "p_survive",
    "confidence",
]


def compact_value(value: Any) -> str:
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.4g}"
    return str(value)


def read_prompt_spec(path: Path) -> str:
    return path.read_text(encoding="utf-8").strip()


def simplify_prompt_spec(prompt_spec: str) -> str:
    guide_index = prompt_spec.find("# Training Distribution Guide")
    guide = prompt_spec[guide_index:].strip() if guide_index >= 0 else ""
    return (
        "Task: predict whether a corporate open-source project survives by 2025 using only the provided H1-H5 variables. "
        "Do not use project popularity, brand reputation, repository name, organization name, or external knowledge. "
        "Names are identifiers only.\n\n"
        "Variable meanings: h1 is domain fit; h2 is company dominance duration/share; h3 is motivation coding; "
        "h4 is cross-company collaboration; h5 is transparency, discussion, review, and shared-module collaboration.\n\n"
        f"{guide}\n\n"
        "Return ONLY this JSON object shape:\n"
        '{"project_id":1,"p_survive":0.0,"confidence":0.0,"rationale":"under 20 words"}\n'
        "All numeric values must be between 0 and 1."
    )


def compact_distribution_prompt_spec(guide: str) -> str:
    compact_guide = " ".join(str(guide).replace("# Training Distribution Guide", "").split())
    return (
        "Predict whether a corporate open-source project survives by 2025. "
        "Use only the supplied H1-H5 variables. Repository and company names are identifiers only; "
        "do not use brand reputation, popularity, or external knowledge. "
        "Variable meanings: h1_is_match=domain fit; "
        "h2_dominance_share=fraction of observed months dominated by the company; "
        "h3_motivation_category/subcategory=motivation labels derived from H3 one-hot indicators; "
        "h4_collaboration_company_total=number of collaborating companies; "
        "h5_doc_transparency_score=document transparency; "
        "h5_issue_comment_ratio=share of issues with comments; "
        "h5_pr_comment_ratio=share of pull requests with comments; "
        "h5_reviewed_pr_ratio=share of pull requests with code review. "
        f"Training-only calibration: {compact_guide} "
        "Use the calibration as empirical tendencies, not deterministic rules. "
        "Start from the base survival rate, then adjust upward for stronger survival-associated signals "
        "and downward for weak transparency, weak review, weak collaboration, or weak domain fit. "
        'Return only JSON: {"project_id":1,"p_survive":0.0,"confidence":0.0,"rationale":"under 20 words"}. '
        "p_survive and confidence must be numbers between 0 and 1."
    )


def compact_base_prompt_spec() -> str:
    return (
        "Predict whether a corporate open-source project survives by 2025. "
        "Use only the supplied H1-H5 variables. Repository and company names are identifiers only; "
        "do not use brand reputation, popularity, or external knowledge. "
        "Variable meanings: h1_is_match=domain fit; "
        "h2_dominance_share=fraction of observed months dominated by the company; "
        "h3_motivation_category/subcategory=motivation labels derived from H3 one-hot indicators; "
        "h4_collaboration_company_total=number of collaborating companies; "
        "h5_doc_transparency_score=document transparency; "
        "h5_issue_comment_ratio=share of issues with comments; "
        "h5_pr_comment_ratio=share of pull requests with comments; "
        "h5_reviewed_pr_ratio=share of pull requests with code review. "
        "Higher domain fit, review, transparency, discussion, and cross-company collaboration "
        "usually support survival. High dominance can be risky when it implies dependence on one company, "
        "but it may support survival when paired with strong collaboration and transparency. "
        'Return only JSON: {"project_id":1,"p_survive":0.0,"confidence":0.0,"rationale":"under 20 words"}. '
        "p_survive and confidence must be numbers between 0 and 1."
    )


def feature_columns(frame: pd.DataFrame, feature_limit: int) -> list[str]:
    cols = [col for col in frame.columns if col not in ID_COLS and col not in EXCLUDED_FEATURE_COLS]
    return cols[: int(feature_limit)]


def active_h3_label(row: pd.Series, columns: list[str], prefix: str) -> str:
    for col in columns:
        if not col.startswith(prefix):
            continue
        value = pd.to_numeric(pd.Series([row.get(col)]), errors="coerce").iloc[0]
        if pd.notna(value) and float(value) >= 0.5:
            return col.removeprefix(prefix)
    return "none"


def compact_feature_values(row: pd.Series, columns: list[str]) -> dict[str, Any]:
    features: dict[str, Any] = {}
    has_h3_category = any(col.startswith(H3_CATEGORY_PREFIX) for col in columns)
    has_h3_subcategory = any(col.startswith(H3_SUBCATEGORY_PREFIX) for col in columns)
    for col in columns:
        if col in ID_COLS or col in EXCLUDED_FEATURE_COLS:
            continue
        if col.startswith(H3_CATEGORY_PREFIX) or col.startswith(H3_SUBCATEGORY_PREFIX):
            continue
        value = row.get(col)
        if pd.isna(value):
            continue
        features[col] = compact_value(value)
    if has_h3_category:
        features["h3_motivation_category"] = active_h3_label(row, columns, H3_CATEGORY_PREFIX)
    if has_h3_subcategory:
        features["h3_motivation_subcategory"] = active_h3_label(row, columns, H3_SUBCATEGORY_PREFIX)
    return features


def row_payload(row: pd.Series, project_id: int, columns: list[str]) -> dict[str, Any]:
    return {
        "project_id": int(project_id),
        "repo_full_name": str(row.get("repo_full_name", "")),
        "company_name": str(row.get("company_name", "")),
        "features": compact_feature_values(row, columns),
    }


def labeled_example_payload(row: pd.Series, example_id: int, columns: list[str]) -> dict[str, Any]:
    payload = row_payload(row, example_id, columns)
    payload["survived_2025"] = int(row["survived_2025"])
    payload["label_meaning"] = "1=survived by 2025, 0=not survived by 2025"
    return payload


def compact_labeled_example_line(row: pd.Series, example_id: int, columns: list[str]) -> str:
    record: dict[str, Any] = {"id": int(example_id), "y": int(row["survived_2025"])}
    record.update(compact_feature_values(row, columns))
    return json.dumps(record, ensure_ascii=False, separators=(",", ":"))


def compact_labeled_examples_block(examples: pd.DataFrame, columns: list[str]) -> str:
    lines = [compact_labeled_example_line(row, idx + 1, columns) for idx, (_, row) in enumerate(examples.iterrows())]
    return "\n".join(lines)


def build_batch_prompt(batch: pd.DataFrame, prompt_spec: str, feature_limit: int = 80) -> str:
    columns = feature_columns(batch, feature_limit)
    payload = [row_payload(row, idx + 1, columns) for idx, (_, row) in enumerate(batch.iterrows())]
    return (
        f"{prompt_spec}\n\n"
        f"For this batch, predict exactly {len(payload)} projects. Return ONLY a JSON object shaped like "
        '{"predictions":[{"project_id":1,"p_survive":0.0,"confidence":0.0,"rationale":"under 20 words"}]}. '
        f"Return exactly {len(payload)} objects in predictions, "
        "with project_id values matching the input project_id values. "
        "Remember: project and company names are identifiers only.\n\n"
        f"{json.dumps(payload, ensure_ascii=False, indent=2)}"
    )


def build_single_prompt(row: pd.Series, prompt_spec: str, feature_limit: int = 80) -> str:
    frame = pd.DataFrame([row])
    columns = feature_columns(frame, feature_limit)
    payload = row_payload(row, 1, columns)
    return (
        f"{prompt_spec}\n\n"
        "Predict exactly one project. Return a single JSON object, not an array, with project_id set to 1. "
        "Remember: project and company names are identifiers only.\n\n"
        f"{json.dumps(payload, ensure_ascii=False, indent=2)}"
    )


def split_distribution_training_frame(features: pd.DataFrame, sample: pd.DataFrame) -> pd.DataFrame:
    sample_keys = set(sample["repo_full_name"].astype(str))
    train = features[~features["repo_full_name"].astype(str).isin(sample_keys)].copy()
    return train.reset_index(drop=True)


def stratified_fewshot_examples(train_frame: pd.DataFrame, shots: int, random_state: int) -> pd.DataFrame:
    if shots <= 0:
        return train_frame.head(0).copy()
    labels = sorted(train_frame["survived_2025"].dropna().astype(int).unique().tolist())
    if not labels:
        return train_frame.head(0).copy()
    base = int(shots) // len(labels)
    remainder = int(shots) % len(labels)
    parts = []
    for idx, label in enumerate(labels):
        group = train_frame[train_frame["survived_2025"].astype(int) == label]
        size = min(base + (1 if idx < remainder else 0), len(group))
        if size:
            parts.append(group.sample(size, random_state=random_state + idx))
    if not parts:
        return train_frame.head(0).copy()
    return pd.concat(parts, ignore_index=True).sort_values(["survived_2025", "repo_full_name"]).reset_index(drop=True)


def strip_json_fence(text: str) -> str:
    raw = str(text or "").strip()
    if raw.startswith("```"):
        raw = raw.strip("`").strip()
        if raw.lower().startswith("json"):
            raw = raw[4:].strip()
    return raw


def load_json_response(text: str) -> Any:
    raw = strip_json_fence(text)
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        decoder = json.JSONDecoder()
        starts = [idx for idx in (raw.find("{"), raw.find("[")) if idx >= 0]
        for start in sorted(starts):
            try:
                data, _end = decoder.raw_decode(raw[start:])
                return data
            except json.JSONDecodeError:
                continue
        raise


def build_chat_kwargs(
    model: str,
    prompt: str,
    temperature: float | None,
    max_completion_tokens: int | None,
    token_param: str,
    json_mode: bool,
) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a careful JSON-only binary prediction model for empirical software engineering research. "
                    "Answer immediately with the final JSON object only. Do not include markdown or explanation."
                ),
            },
            {"role": "user", "content": prompt},
        ],
    }
    if temperature is not None:
        kwargs["temperature"] = float(temperature)
    if max_completion_tokens is not None:
        kwargs[token_param] = int(max_completion_tokens)
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    return kwargs


def call_llm_json(
    prompt: str,
    model: str,
    base_url: str,
    api_key: str,
    temperature: float | None,
    max_completion_tokens: int | None,
    token_param: str,
    timeout: float,
    json_mode: bool,
) -> str:
    from openai import OpenAI

    client = OpenAI(api_key=api_key, base_url=base_url, timeout=timeout)
    response = client.chat.completions.create(
        **build_chat_kwargs(model, prompt, temperature, max_completion_tokens, token_param, json_mode)
    )
    return response.choices[0].message.content or ""


def clamp01(value: Any) -> float:
    return float(min(1.0, max(0.0, float(value))))


def parse_relaxed_single_response(text: str) -> dict[str, Any]:
    raw = strip_json_fence(text)
    out: dict[str, Any] = {"project_id": 1}
    project_match = re.search(r'"?project_id"?\s*:\s*(\d+)', raw)
    if project_match:
        out["project_id"] = int(project_match.group(1))
    for key in SCORE_KEYS:
        match = re.search(rf'"?{re.escape(key)}"?\s*:\s*(-?\d+(?:\.\d+)?)', raw)
        if not match:
            raise ValueError(f"relaxed parser missing {key}")
        out[key] = clamp01(match.group(1))
    rationale_match = re.search(r'"?rationale"?\s*:\s*"([^"]*)"', raw)
    out["rationale"] = rationale_match.group(1)[:300] if rationale_match else ""
    return out


def parse_simple_single_response(text: str) -> dict[str, Any]:
    try:
        data = load_json_response(text)
        if isinstance(data, dict) and "predictions" in data:
            data = data["predictions"][0]
        if not isinstance(data, dict):
            raise ValueError("LLM response must be a JSON object")
        out: dict[str, Any] = {"project_id": int(data.get("project_id", 1))}
        for key in SCORE_KEYS:
            out[key] = clamp01(data.get(key, np.nan)) if key in data else np.nan
        out["p_survive"] = clamp01(data.get("p_survive"))
        out["confidence"] = clamp01(data.get("confidence", 0.5))
        out["rationale"] = str(data.get("rationale", ""))[:300]
        return out
    except Exception:
        raw = strip_json_fence(text)
        out = {"project_id": 1}
        project_match = re.search(r'"?project_id"?\s*:\s*(\d+)', raw)
        if project_match:
            out["project_id"] = int(project_match.group(1))
        for key in SCORE_KEYS:
            out[key] = np.nan
        for key in ["p_survive", "confidence"]:
            match = re.search(rf'"?{key}"?\s*:\s*(-?\d+(?:\.\d+)?)', raw)
            if not match:
                raise ValueError(f"simple parser missing {key}")
            out[key] = clamp01(match.group(1))
        rationale_match = re.search(r'"?rationale"?\s*:\s*"([^"]*)"', raw)
        out["rationale"] = rationale_match.group(1)[:300] if rationale_match else ""
        return out


def _survival_rate(frame: pd.DataFrame) -> float:
    if frame.empty:
        return float("nan")
    return float(pd.to_numeric(frame["survived_2025"], errors="coerce").mean())


def _feature_summary_rows(frame: pd.DataFrame, feature: str, min_support: int = 10) -> list[dict[str, Any]]:
    series = pd.to_numeric(frame[feature], errors="coerce")
    valid = series.dropna()
    if valid.empty:
        return []
    y = pd.to_numeric(frame["survived_2025"], errors="coerce")
    rows: list[dict[str, Any]] = []
    nunique = int(valid.nunique())
    unique_values = set(valid.round(6).unique().tolist())
    is_binary = unique_values.issubset({0.0, 1.0}) or nunique <= 2
    if is_binary:
        present = series.fillna(0.0) >= 0.5
        absent = ~present
        present_count = int(present.sum())
        absent_count = int(absent.sum())
        if present_count >= min_support and absent_count >= min_support:
            present_rate = float(y[present].mean())
            absent_rate = float(y[absent].mean())
            rows.append(
                {
                    "feature": feature,
                    "split": "present vs absent",
                    "low_support": absent_count,
                    "high_support": present_count,
                    "low_rate": absent_rate,
                    "high_rate": present_rate,
                    "delta": present_rate - absent_rate,
                    "note": "higher when present" if present_rate >= absent_rate else "higher when absent",
                }
            )
        return rows

    if nunique < 5:
        median = float(valid.median())
        low = series <= median
        high = series > median
        if int(low.sum()) < min_support or int(high.sum()) < min_support:
            return []
        low_rate = float(y[low].mean())
        high_rate = float(y[high].mean())
        rows.append(
            {
                "feature": feature,
                "split": f"<= median ({median:.4g}) vs > median",
                "low_support": int(low.sum()),
                "high_support": int(high.sum()),
                "low_rate": low_rate,
                "high_rate": high_rate,
                "delta": high_rate - low_rate,
                "note": "higher at larger values" if high_rate >= low_rate else "higher at smaller values",
            }
        )
        return rows

    low_q = float(valid.quantile(0.33))
    high_q = float(valid.quantile(0.67))
    low = series <= low_q
    high = series >= high_q
    if int(low.sum()) < min_support or int(high.sum()) < min_support:
        median = float(valid.median())
        low = series <= median
        high = series > median
        if int(low.sum()) < min_support or int(high.sum()) < min_support:
            return []
        low_rate = float(y[low].mean())
        high_rate = float(y[high].mean())
        split = f"<= median ({median:.4g}) vs > median"
    else:
        low_rate = float(y[low].mean())
        high_rate = float(y[high].mean())
        split = f"<= {low_q:.4g} vs >= {high_q:.4g}"
    rows.append(
        {
            "feature": feature,
            "split": split,
            "low_support": int(low.sum()),
            "high_support": int(high.sum()),
            "low_rate": low_rate,
            "high_rate": high_rate,
            "delta": high_rate - low_rate,
            "note": "higher at larger values" if high_rate >= low_rate else "higher at smaller values",
        }
    )
    return rows


def build_distribution_guide(train_frame: pd.DataFrame, max_features: int = 5) -> str:
    candidates = [col for col in train_frame.columns if col not in ID_COLS and col != "survived_2025"]
    rows: list[dict[str, Any]] = []
    for feature in candidates:
        rows.extend(_feature_summary_rows(train_frame, feature))
    if not rows:
        return (
            "# Training Distribution Guide\n\n"
            f"Training rows: {len(train_frame)}\n"
            f"Overall survival rate: {_survival_rate(train_frame):.3f}\n\n"
            "Use these empirical tendencies as calibration, not absolute rules.\n"
        )
    ranked = sorted(rows, key=lambda item: abs(float(item["delta"])), reverse=True)[: int(max_features)]
    lines = [
        "# Training Distribution Guide",
        "",
        f"Training rows: {len(train_frame)}.",
        f"Overall survival rate: {_survival_rate(train_frame):.3f}.",
        "Strong empirical patterns from training-only data:",
    ]
    for row in ranked:
        lines.append(
            "- {feature}: split {split}; low-rate {low_rate:.3f}; high-rate {high_rate:.3f}; delta {delta:.3f}; {note}.".format(
                **row
            )
        )
    lines.extend(
        [
            "",
            "Use these empirical tendencies as calibration, not absolute rules.",
            "",
        ]
    )
    return "\n".join(lines)


def build_distribution_prompt_spec(
    base_prompt_spec: str,
    train_frame: pd.DataFrame,
    guide_output: Path,
    prompt_output: Path,
    max_features: int,
) -> str:
    del base_prompt_spec
    guide = build_distribution_guide(train_frame, max_features=max_features)
    guide_output.parent.mkdir(parents=True, exist_ok=True)
    prompt_output.parent.mkdir(parents=True, exist_ok=True)
    guide_output.write_text(guide, encoding="utf-8")
    prompt_spec = compact_distribution_prompt_spec(guide)
    prompt_output.write_text(prompt_spec + "\n", encoding="utf-8")
    return prompt_spec


def build_fewshot_prompt_spec(
    distribution_prompt_spec: str,
    examples: pd.DataFrame,
    examples_output: Path,
    prompt_output: Path,
    feature_limit: int,
) -> str:
    examples_output.parent.mkdir(parents=True, exist_ok=True)
    prompt_output.parent.mkdir(parents=True, exist_ok=True)
    examples.to_csv(examples_output, index=False)
    columns = feature_columns(examples, feature_limit)
    examples_block = compact_labeled_examples_block(examples, columns)
    prompt_spec = (
        f"{distribution_prompt_spec} "
        "Below are labeled training examples from the training-only set. "
        "Learn how H1-H5 patterns map to survival labels, but do not copy labels mechanically. "
        "Use them together with the distribution calibration.\n\n"
        "Few-shot training examples, one compact JSON object per line. y=1 means survived; y=0 means not survived:\n"
        f"{examples_block}\n\n"
        'For the next project, return only JSON: {"project_id":1,"p_survive":0.0,"confidence":0.0,"rationale":"under 20 words"}.'
    )
    prompt_output.write_text(prompt_spec + "\n", encoding="utf-8")
    return prompt_spec


def build_fewshot_only_prompt_spec(
    examples: pd.DataFrame,
    examples_output: Path,
    prompt_output: Path,
    feature_limit: int,
) -> str:
    examples_output.parent.mkdir(parents=True, exist_ok=True)
    prompt_output.parent.mkdir(parents=True, exist_ok=True)
    examples.to_csv(examples_output, index=False)
    columns = feature_columns(examples, feature_limit)
    examples_block = compact_labeled_examples_block(examples, columns)
    prompt_spec = (
        f"{compact_base_prompt_spec()} "
        "Below are labeled training examples from the training-only set. "
        "Learn how H1-H5 patterns map to survival labels. "
        "Do not use any training distribution summary because none is provided.\n\n"
        "Few-shot training examples, one compact JSON object per line. y=1 means survived; y=0 means not survived:\n"
        f"{examples_block}\n\n"
        'For the next project, return only JSON: {"project_id":1,"p_survive":0.0,"confidence":0.0,"rationale":"under 20 words"}.'
    )
    prompt_output.write_text(prompt_spec + "\n", encoding="utf-8")
    return prompt_spec


def parse_batch_response(text: str) -> list[dict[str, Any]]:
    data = load_json_response(text)
    if isinstance(data, dict) and "predictions" in data:
        data = data["predictions"]
    if not isinstance(data, list):
        raise ValueError("LLM response must be a JSON array")
    parsed = []
    for item in data:
        if not isinstance(item, dict):
            raise ValueError("each prediction must be a JSON object")
        out = {"project_id": int(item["project_id"])}
        for key in SCORE_KEYS:
            out[key] = clamp01(item.get(key, np.nan))
        out["rationale"] = str(item.get("rationale", ""))[:300]
        parsed.append(out)
    return parsed


def parse_single_response(text: str) -> dict[str, Any]:
    try:
        data = load_json_response(text)
    except json.JSONDecodeError:
        return parse_relaxed_single_response(text)
    if isinstance(data, dict) and "predictions" in data:
        predictions = data["predictions"]
        if not predictions:
            raise ValueError("LLM response predictions array is empty")
        data = predictions[0]
    if not isinstance(data, dict):
        raise ValueError("LLM response must be a JSON object")
    out = {"project_id": int(data.get("project_id", 1))}
    for key in SCORE_KEYS:
        out[key] = clamp01(data.get(key, np.nan))
    out["rationale"] = str(data.get("rationale", ""))[:300]
    return out


def parse_response_for_args(text: str, args: argparse.Namespace) -> dict[str, Any]:
    if getattr(args, "simple_output", False):
        return parse_simple_single_response(text)
    return parse_single_response(text)


def stratified_project_sample(features: pd.DataFrame, per_label: int, random_state: int) -> pd.DataFrame:
    parts = []
    for _label, group in features.groupby("survived_2025", sort=True):
        size = min(int(per_label), len(group))
        parts.append(group.sample(size, random_state=random_state) if size else group.head(0))
    return pd.concat(parts, ignore_index=True).sort_values(["survived_2025", "repo_full_name"]).reset_index(drop=True)


def load_sample_frame(features: pd.DataFrame, sample_source: Path, per_label: int, random_state: int) -> pd.DataFrame:
    if sample_source.exists():
        source = pd.read_csv(sample_source)
        if "repo_full_name" in source.columns:
            repo_order = source["repo_full_name"].astype(str).drop_duplicates().tolist()
            sample = features[features["repo_full_name"].astype(str).isin(repo_order)].copy()
            sample["repo_full_name"] = pd.Categorical(sample["repo_full_name"].astype(str), categories=repo_order, ordered=True)
            return sample.sort_values("repo_full_name").reset_index(drop=True)
    return stratified_project_sample(features, per_label, random_state)


def metric_row(frame: pd.DataFrame, model: str, protocol: str) -> dict[str, object]:
    clean = frame.dropna(subset=["y_true_survived", "p_survive"]).copy()
    y = clean["y_true_survived"].astype(int).to_numpy()
    p = clean["p_survive"].astype(float).to_numpy()
    pred = (p >= 0.5).astype(int)
    return {
        "protocol": protocol,
        "model": model,
        "n": int(len(clean)),
        "accuracy": float(accuracy_score(y, pred)) if len(clean) else np.nan,
        "roc_auc": float(roc_auc_score(y, p)) if len(set(y)) == 2 else np.nan,
        "pr_auc": float(average_precision_score(y, p)) if len(set(y)) == 2 else np.nan,
        "brier": float(brier_score_loss(y, p)) if len(clean) else np.nan,
        "status": "ok" if len(clean) else "no_valid_predictions",
    }


def compare_llm_with_ml(llm_predictions: pd.DataFrame, ml_predictions: pd.DataFrame) -> pd.DataFrame:
    llm_success = llm_predictions[llm_predictions["p_survive"].notna()].copy()
    rows = [metric_row(llm_success, "llm", "sample")]
    if llm_success.empty:
        return pd.DataFrame(rows)
    sample_keys = llm_success[["repo_full_name"]].drop_duplicates()
    merged = ml_predictions.merge(sample_keys, on="repo_full_name", how="inner")
    for (protocol, model), group in merged.groupby(["protocol", "model"]):
        rows.append(metric_row(group, str(model), str(protocol)))
    return pd.DataFrame(rows).sort_values(["protocol", "model"]).reset_index(drop=True)


def batch_slices(frame: pd.DataFrame, batch_size: int):
    for start in range(0, len(frame), int(batch_size)):
        yield start, frame.iloc[start : start + int(batch_size)].copy()


def predict_batch(batch: pd.DataFrame, start_index: int, prompt_spec: str, args: argparse.Namespace, api_key: str) -> list[dict[str, Any]]:
    prompt = build_batch_prompt(batch, prompt_spec, args.feature_limit)
    response_text = ""
    error = ""
    start = time.monotonic()
    for attempt in range(args.retries + 1):
        try:
            response_text = call_llm_json(
                prompt,
                args.model,
                args.base_url,
                api_key,
                temperature=args.temperature,
                max_completion_tokens=args.max_completion_tokens,
                token_param=args.token_param,
                timeout=args.timeout,
                json_mode=args.json_mode,
            )
            parsed = parse_batch_response(response_text)
            by_id = {int(item["project_id"]): item for item in parsed}
            rows = []
            for local_id, (_, feature_row) in enumerate(batch.iterrows(), start=1):
                pred = by_id.get(local_id, {})
                row = {
                    "repo_full_name": feature_row["repo_full_name"],
                    "company_name": feature_row.get("company_name", ""),
                    "model": args.model,
                    "base_url": args.base_url,
                    "y_true_survived": int(feature_row["survived_2025"]),
                    "batch_index": int(start_index),
                    "project_id": int(local_id),
                    "error": "" if pred else "missing_project_prediction",
                    "raw_response_preview": "",
                    "duration_s": round(time.monotonic() - start, 3),
                }
                for key in SCORE_KEYS:
                    row[key] = pred.get(key, np.nan)
                row["pred_survived"] = int(row["p_survive"] >= 0.5) if pd.notna(row["p_survive"]) else np.nan
                row["rationale"] = pred.get("rationale", "")
                rows.append(row)
            return rows
        except Exception as exc:
            error = safe_error(exc, response_text)
            if is_quota_error(error):
                break
            if attempt < args.retries:
                time.sleep(args.retry_sleep * (attempt + 1))
    rows = []
    for local_id, (_, feature_row) in enumerate(batch.iterrows(), start=1):
        rows.append(
            {
                "repo_full_name": feature_row["repo_full_name"],
                "company_name": feature_row.get("company_name", ""),
                "model": args.model,
                "base_url": args.base_url,
                "y_true_survived": int(feature_row["survived_2025"]),
                "batch_index": int(start_index),
                "project_id": int(local_id),
                **{key: np.nan for key in SCORE_KEYS},
                "pred_survived": np.nan,
                "rationale": "",
                "error": error,
                "raw_response_preview": str(response_text or "").replace("\n", " ").strip()[:500],
                "duration_s": round(time.monotonic() - start, 3),
            }
        )
    return rows


def prediction_row_from_item(
    feature_row: pd.Series,
    pred: dict[str, Any],
    args: argparse.Namespace,
    batch_index: int,
    project_id: int,
    error: str,
    raw_response: str,
    duration_s: float,
) -> dict[str, Any]:
    row = {
        "repo_full_name": feature_row["repo_full_name"],
        "company_name": feature_row.get("company_name", ""),
        "model": args.model,
        "base_url": args.base_url,
        "y_true_survived": int(feature_row["survived_2025"]),
        "batch_index": int(batch_index),
        "project_id": int(project_id),
        "error": error,
        "raw_response_preview": str(raw_response or "").replace("\n", " ").strip()[:500] if error else "",
        "duration_s": round(float(duration_s), 3),
    }
    for key in SCORE_KEYS:
        row[key] = pred.get(key, np.nan)
    row["pred_survived"] = int(row["p_survive"] >= 0.5) if pd.notna(row["p_survive"]) else np.nan
    row["rationale"] = pred.get("rationale", "")
    return row


def predict_one(feature_row: pd.Series, index: int, prompt_spec: str, args: argparse.Namespace, api_key: str) -> dict[str, Any]:
    prompt = build_single_prompt(feature_row, prompt_spec, args.feature_limit)
    response_text = ""
    error = ""
    start = time.monotonic()
    for attempt in range(args.retries + 1):
        try:
            response_text = call_llm_json(
                prompt,
                args.model,
                args.base_url,
                api_key,
                temperature=args.temperature,
                max_completion_tokens=args.max_completion_tokens,
                token_param=args.token_param,
                timeout=args.timeout,
                json_mode=args.json_mode,
            )
            pred = parse_response_for_args(response_text, args)
            return prediction_row_from_item(feature_row, pred, args, index, 1, "", "", time.monotonic() - start)
        except Exception as exc:
            error = safe_error(exc, response_text)
            if is_quota_error(error):
                break
            if attempt < args.retries:
                time.sleep(args.retry_sleep * (attempt + 1))
    return prediction_row_from_item(
        feature_row,
        {key: np.nan for key in SCORE_KEYS} | {"rationale": ""},
        args,
        index,
        1,
        error,
        response_text,
        time.monotonic() - start,
    )


def run_llm_batches(sample: pd.DataFrame, prompt_spec: str, args: argparse.Namespace, api_key: str) -> pd.DataFrame:
    existing = pd.read_csv(args.llm_output) if args.llm_output.exists() else pd.DataFrame()
    rows = []
    completed = set()
    if not existing.empty:
        ok = existing[existing["p_survive"].notna() & existing["error"].fillna("").astype(str).str.strip().eq("")]
        rows = ok.to_dict("records")
        completed = set(ok["repo_full_name"].astype(str))
    pending = sample[~sample["repo_full_name"].astype(str).isin(completed)].reset_index(drop=True)

    if args.mode == "single":
        if args.workers <= 1:
            for idx, (_, row) in enumerate(pending.iterrows(), start=len(rows)):
                rows.append(predict_one(row, idx, prompt_spec, args, api_key))
                pd.DataFrame(rows).to_csv(args.llm_output, index=False)
            return pd.DataFrame(rows)
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = {
                executor.submit(predict_one, row, idx, prompt_spec, args, api_key)
                for idx, (_, row) in enumerate(pending.iterrows(), start=len(rows))
            }
            while futures:
                done, futures = wait(futures, return_when=FIRST_COMPLETED)
                for future in done:
                    rows.append(future.result())
                pd.DataFrame(rows).to_csv(args.llm_output, index=False)
            return pd.DataFrame(rows)

    def submit(executor: ThreadPoolExecutor, item: tuple[int, pd.DataFrame]):
        start, batch = item
        return executor.submit(predict_batch, batch, start, prompt_spec, args, api_key)

    batches = list(batch_slices(pending, args.batch_size))
    if args.workers <= 1:
        for start, batch in batches:
            rows.extend(predict_batch(batch, start, prompt_spec, args, api_key))
            pd.DataFrame(rows).to_csv(args.llm_output, index=False)
        return pd.DataFrame(rows)

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        iterator = iter(batches)
        futures = set()
        while True:
            while len(futures) < args.workers:
                try:
                    futures.add(submit(executor, next(iterator)))
                except StopIteration:
                    break
            if not futures:
                break
            done, futures = wait(futures, return_when=FIRST_COMPLETED)
            for future in done:
                rows.extend(future.result())
            pd.DataFrame(rows).to_csv(args.llm_output, index=False)
    return pd.DataFrame(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run project-level batched LLM survival prediction.")
    parser.add_argument("--features", type=Path, default=DEFAULT_FEATURES)
    parser.add_argument("--ml-predictions", type=Path, default=DEFAULT_ML_PREDICTIONS)
    parser.add_argument("--prompt-spec", type=Path, default=DEFAULT_PROMPT_SPEC)
    parser.add_argument(
        "--prompt-mode",
        choices=["zero-shot", "distribution", "fewshot", "fewshot-only"],
        default="zero-shot",
    )
    parser.add_argument("--llm-output", type=Path, default=DEFAULT_LLM_OUTPUT)
    parser.add_argument("--comparison-output", type=Path, default=DEFAULT_COMPARISON_OUTPUT)
    parser.add_argument("--dry-run-prompts", type=Path, default=DEFAULT_DRY_RUN_PROMPTS)
    parser.add_argument("--sample-source", type=Path, default=DEFAULT_SAMPLE_SOURCE)
    parser.add_argument("--distribution-guide-output", type=Path, default=DEFAULT_DISTRIBUTION_GUIDE_OUTPUT)
    parser.add_argument("--distribution-prompt-output", type=Path, default=DEFAULT_DISTRIBUTION_PROMPT_OUTPUT)
    parser.add_argument("--distribution-top-k", type=int, default=5)
    parser.add_argument("--fewshot-examples-output", type=Path, default=DEFAULT_FEWSHOT_EXAMPLES_OUTPUT)
    parser.add_argument("--fewshot-prompt-output", type=Path, default=DEFAULT_FEWSHOT_PROMPT_OUTPUT)
    parser.add_argument("--fewshot-shots", type=int, default=8)
    parser.add_argument("--per-label", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=5)
    parser.add_argument("--mode", choices=["single", "batch"], default="single")
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--model", default="deepseek-v4-flash")
    parser.add_argument("--base-url", default="https://api.deepseek.com")
    parser.add_argument("--api-key-env", default="DEEPSEEK_API_KEY")
    parser.add_argument("--feature-limit", type=int, default=80)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--retries", type=int, default=1)
    parser.add_argument("--retry-sleep", type=float, default=2.0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--max-completion-tokens", type=int, default=4096)
    parser.add_argument("--token-param", choices=["max_completion_tokens", "max_tokens"], default="max_tokens")
    parser.add_argument("--json-mode", action="store_true")
    parser.add_argument("--simple-output", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    features = pd.read_csv(args.features)
    base_prompt_spec = ""
    if args.prompt_mode in {"zero-shot", "distribution", "fewshot"}:
        base_prompt_spec = read_prompt_spec(args.prompt_spec)
    if args.prompt_mode in {"distribution", "fewshot", "fewshot-only"}:
        sample = load_sample_frame(features, args.sample_source, args.per_label, args.random_state)
        train_frame = split_distribution_training_frame(features, sample)
        if args.prompt_mode == "fewshot-only":
            examples = stratified_fewshot_examples(train_frame, args.fewshot_shots, args.random_state)
            prompt_spec = build_fewshot_only_prompt_spec(
                examples,
                args.fewshot_examples_output,
                args.fewshot_prompt_output,
                args.feature_limit,
            )
        else:
            prompt_spec = build_distribution_prompt_spec(
                base_prompt_spec,
                train_frame,
                args.distribution_guide_output,
                args.distribution_prompt_output,
                args.distribution_top_k,
            )
        if args.prompt_mode == "fewshot":
            examples = stratified_fewshot_examples(train_frame, args.fewshot_shots, args.random_state)
            prompt_spec = build_fewshot_prompt_spec(
                prompt_spec,
                examples,
                args.fewshot_examples_output,
                args.fewshot_prompt_output,
                args.feature_limit,
            )
    else:
        sample = stratified_project_sample(features, args.per_label, args.random_state)
        prompt_spec = base_prompt_spec
    if args.simple_output and args.prompt_mode == "zero-shot":
        prompt_spec = simplify_prompt_spec(prompt_spec)
    args.llm_output.parent.mkdir(parents=True, exist_ok=True)

    if args.dry_run:
        rows = []
        if args.mode == "single":
            for idx, (_, row) in enumerate(sample.iterrows()):
                rows.append({"batch_index": idx, "n": 1, "prompt": build_single_prompt(row, prompt_spec, args.feature_limit)})
        else:
            for start, batch in batch_slices(sample, args.batch_size):
                rows.append({"batch_index": start, "n": len(batch), "prompt": build_batch_prompt(batch, prompt_spec, args.feature_limit)})
        pd.DataFrame(rows).to_csv(args.dry_run_prompts, index=False)
        print(f"wrote dry-run prompts: {args.dry_run_prompts} batches={len(rows)} projects={len(sample)}")
        return 0

    os.environ.setdefault("OPENAI_API_KEY", os.environ.get(args.api_key_env, ""))
    api_key = api_key_from_env(args.api_key_env)
    llm_predictions = run_llm_batches(sample, prompt_spec, args, api_key)
    llm_predictions.to_csv(args.llm_output, index=False)
    if args.ml_predictions.exists():
        comparison = compare_llm_with_ml(llm_predictions, pd.read_csv(args.ml_predictions))
        comparison.to_csv(args.comparison_output, index=False)
        print(f"wrote comparison: {args.comparison_output} rows={len(comparison)}")
        print(comparison.to_string(index=False))
    print(f"wrote LLM predictions: {args.llm_output} rows={len(llm_predictions)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
