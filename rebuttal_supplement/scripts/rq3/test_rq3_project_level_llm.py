#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import unittest

import pandas as pd

from rq3_project_level_llm import (
    build_batch_prompt,
    build_chat_kwargs,
    build_single_prompt,
    compact_base_prompt_spec,
    compact_distribution_prompt_spec,
    feature_columns,
    build_fewshot_only_prompt_spec,
    build_fewshot_prompt_spec,
    build_distribution_guide,
    build_distribution_prompt_spec,
    labeled_example_payload,
    simplify_prompt_spec,
    split_distribution_training_frame,
    parse_batch_response,
    parse_relaxed_single_response,
    parse_single_response,
    row_payload,
    stratified_fewshot_examples,
    stratified_project_sample,
)


class ProjectLevelLLMTests(unittest.TestCase):
    def test_build_batch_prompt_uses_markdown_spec_and_multiple_projects(self) -> None:
        features = pd.DataFrame(
            [
                {
                    "repo_full_name": "org/alpha",
                    "company_name": "Acme",
                    "survived_2025": 1,
                    "h1_is_match": 1,
                    "h2_dominance_duration": 10,
                    "h2_dominance_share": 0.5,
                    "h5_reviewed_pr_ratio": 0.3,
                },
                {
                    "repo_full_name": "org/beta",
                    "company_name": "Acme",
                    "survived_2025": 0,
                    "h1_is_match": 0,
                    "h2_dominance_duration": 1,
                    "h2_dominance_share": 0.1,
                    "h5_reviewed_pr_ratio": 0.0,
                },
            ]
        )
        spec = "Use only the provided H1-H5 variables.\nReturn ONLY valid JSON."

        prompt = build_batch_prompt(features, spec, feature_limit=20)

        self.assertIn("Use only the provided H1-H5 variables.", prompt)
        self.assertIn('"project_id": 1', prompt)
        self.assertIn('"project_id": 2', prompt)
        self.assertIn("org/alpha", prompt)
        self.assertIn("org/beta", prompt)
        self.assertIn('"predictions"', prompt)
        self.assertNotIn("survived_2025", prompt)

    def test_feature_columns_match_project_level_ml_scope(self) -> None:
        features = pd.DataFrame(
            [
                {
                    "repo_full_name": "org/alpha",
                    "company_name": "Acme",
                    "category": "tool",
                    "survived_2025": 1,
                    "h1_is_match": 1,
                    "h2_dominance_duration": 10,
                    "h2_dominance_share": 0.5,
                    "h5_reviewed_pr_ratio": 0.3,
                    "h5_shared_module_ratio": 0.2,
                }
            ]
        )

        cols = feature_columns(features, feature_limit=20)

        self.assertIn("h1_is_match", cols)
        self.assertIn("h2_dominance_share", cols)
        self.assertIn("h5_reviewed_pr_ratio", cols)
        self.assertNotIn("h2_dominance_duration", cols)
        self.assertNotIn("h5_shared_module_ratio", cols)

    def test_row_payload_compacts_h3_one_hot_columns(self) -> None:
        row = pd.Series(
            {
                "repo_full_name": "org/alpha",
                "company_name": "Acme",
                "h1_is_match": 1,
                "h3_motivation_category__economic": 0,
                "h3_motivation_category__social": 0,
                "h3_motivation_category__technological": 1,
                "h3_motivation_subcategory__T1": 0,
                "h3_motivation_subcategory__T2": 0,
                "h3_motivation_subcategory__T3": 1,
            }
        )

        payload = row_payload(row, 1, list(row.index))

        self.assertEqual(payload["features"]["h3_motivation_category"], "technological")
        self.assertEqual(payload["features"]["h3_motivation_subcategory"], "T3")
        self.assertNotIn("h3_motivation_category__technological", payload["features"])
        self.assertNotIn("h3_motivation_subcategory__T3", payload["features"])

    def test_build_single_prompt_uses_markdown_spec_without_label(self) -> None:
        row = pd.Series(
            {
                "repo_full_name": "org/alpha",
                "company_name": "Acme",
                "survived_2025": 1,
                "h1_is_match": 1,
                "h5_reviewed_pr_ratio": 0.3,
            }
        )

        prompt = build_single_prompt(row, "Use only H1-H5.", feature_limit=20)

        self.assertIn("Use only H1-H5.", prompt)
        self.assertIn('"project_id": 1', prompt)
        self.assertNotIn("survived_2025", prompt)

    def test_parse_single_response_accepts_plain_object(self) -> None:
        parsed = parse_single_response(
            '{"project_id":1,"p_survive":0.7,"confidence":0.6,'
            '"h1_domain_fit_score":0.8,"h2_dominance_risk_score":0.2,'
            '"h3_motivation_score":0.5,"h4_collaboration_score":0.4,'
            '"h5_transparency_score":0.9,"rationale":"ok"}'
        )

        self.assertEqual(parsed["project_id"], 1)
        self.assertAlmostEqual(parsed["p_survive"], 0.7)

    def test_parse_relaxed_single_response_extracts_fixed_fields_from_malformed_json(self) -> None:
        parsed = parse_relaxed_single_response(
            """
            {
              "project_id": 1,
              "h1_domain_fit_score": 0.0,
              h2_dominance_risk_score: 0.1,
              "h3_motivation_score": 0.4,
              "h4_collaboration_score": 0.3,
              "h5_transparency_score": 0.2,
              "p_survive": 0.35,
              "confidence": 0.6,
              "rationale": "Low transparency and collaboration."
            """
        )

        self.assertEqual(parsed["project_id"], 1)
        self.assertAlmostEqual(parsed["h2_dominance_risk_score"], 0.1)
        self.assertAlmostEqual(parsed["p_survive"], 0.35)
        self.assertEqual(parsed["rationale"], "Low transparency and collaboration.")

    def test_build_chat_kwargs_can_enable_json_mode(self) -> None:
        kwargs = build_chat_kwargs(
            model="m",
            prompt="Return JSON.",
            temperature=0.0,
            max_completion_tokens=100,
            token_param="max_tokens",
            json_mode=True,
        )

        self.assertEqual(kwargs["response_format"], {"type": "json_object"})
        self.assertEqual(kwargs["max_tokens"], 100)

    def test_simplify_prompt_spec_requests_minimal_output(self) -> None:
        spec = simplify_prompt_spec("Base prompt with h1_domain_fit_score and h2_dominance_risk_score")

        self.assertIn("p_survive", spec)
        self.assertIn("confidence", spec)
        self.assertNotIn("h1_domain_fit_score", spec)
        self.assertNotIn("h2_dominance_risk_score", spec)

    def test_parse_batch_response_extracts_scores_and_errors(self) -> None:
        response = """
        {
          "predictions": [
            {
              "project_id": 1,
              "p_survive": 0.73,
              "confidence": 0.68,
              "h1_domain_fit_score": 0.8,
              "h2_dominance_risk_score": 0.3,
              "h3_motivation_score": 0.7,
              "h4_collaboration_score": 0.6,
              "h5_transparency_score": 0.9,
              "rationale": "Strong transparency and fit."
            }
          ]
        }
        """

        parsed = parse_batch_response(response)

        self.assertEqual(len(parsed), 1)
        self.assertEqual(parsed[0]["project_id"], 1)
        self.assertAlmostEqual(parsed[0]["p_survive"], 0.73)
        self.assertAlmostEqual(parsed[0]["confidence"], 0.68)
        self.assertEqual(parsed[0]["rationale"], "Strong transparency and fit.")

    def test_parse_batch_response_accepts_fenced_json_with_surrounding_whitespace(self) -> None:
        response = """```json
        {"predictions":[{"project_id":2,"p_survive":1.2,"confidence":-0.1,
        "h1_domain_fit_score":0.5,"h2_dominance_risk_score":0.4,
        "h3_motivation_score":0.3,"h4_collaboration_score":0.2,
        "h5_transparency_score":0.1,"rationale":"ok"}]}
        ```"""

        parsed = parse_batch_response(response)

        self.assertEqual(parsed[0]["project_id"], 2)
        self.assertEqual(parsed[0]["p_survive"], 1.0)
        self.assertEqual(parsed[0]["confidence"], 0.0)

    def test_parse_batch_response_extracts_json_from_prefixed_text(self) -> None:
        response = (
            'Here is the JSON response:\n'
            '{"predictions":[{"project_id":1,"p_survive":0.62,"confidence":0.7,'
            '"rationale":"moderate review and collaboration"}]}'
        )

        parsed = parse_batch_response(response)

        self.assertEqual(parsed[0]["project_id"], 1)
        self.assertAlmostEqual(parsed[0]["p_survive"], 0.62)

    def test_stratified_project_sample_balances_labels(self) -> None:
        features = pd.DataFrame(
            {
                "repo_full_name": [f"repo/{idx}" for idx in range(12)],
                "survived_2025": [0] * 8 + [1] * 4,
            }
        )

        sample = stratified_project_sample(features, per_label=3, random_state=1)

        self.assertEqual(len(sample), 6)
        self.assertEqual(sample["survived_2025"].value_counts().to_dict(), {0: 3, 1: 3})

    def test_split_distribution_training_frame_excludes_sample_projects(self) -> None:
        features = pd.DataFrame(
            {
                "repo_full_name": ["a", "b", "c", "d"],
                "survived_2025": [0, 1, 0, 1],
            }
        )
        sample = pd.DataFrame({"repo_full_name": ["a", "d"]})

        train = split_distribution_training_frame(features, sample)

        self.assertEqual(train["repo_full_name"].tolist(), ["b", "c"])

    def test_build_distribution_guide_contains_rates_and_feature_bins(self) -> None:
        train = pd.DataFrame(
            {
                "repo_full_name": [f"r{i}" for i in range(20)],
                "survived_2025": [0] * 10 + [1] * 10,
                "h5_reviewed_pr_ratio": [0.0, 0.1, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55,
                                         0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.96, 1.0],
                "h1_is_match": [0] * 10 + [1] * 10,
            }
        )

        guide = build_distribution_guide(train, max_features=2)

        self.assertIn("Training Distribution Guide", guide)
        self.assertIn("Overall survival rate", guide)
        self.assertIn("h5_reviewed_pr_ratio", guide)
        self.assertIn("Use these empirical tendencies as calibration", guide)

    def test_build_distribution_prompt_spec_writes_outputs(self) -> None:
        train = pd.DataFrame(
            {
                "repo_full_name": ["r1", "r2"],
                "survived_2025": [0, 1],
                "h1_is_match": [0, 1],
            }
        )

        guide_path = "/tmp/rq3_test_guide.md"
        prompt_path = "/tmp/rq3_test_prompt.md"
        spec = build_distribution_prompt_spec(
            "Base prompt.",
            train,
            guide_output=__import__("pathlib").Path(guide_path),
            prompt_output=__import__("pathlib").Path(prompt_path),
            max_features=1,
        )

        self.assertIn("Training-only calibration", spec)
        self.assertIn("Training Distribution Guide", __import__("pathlib").Path(guide_path).read_text(encoding="utf-8"))
        self.assertTrue(__import__("pathlib").Path(guide_path).exists())
        self.assertTrue(__import__("pathlib").Path(prompt_path).exists())

    def test_compact_distribution_prompt_spec_uses_simple_json_output(self) -> None:
        guide = (
            "# Training Distribution Guide\n\n"
            "Training rows: 812.\n"
            "Overall survival rate: 0.288.\n"
            "- h5_reviewed_pr_ratio: split <= 0 vs >= 0.2; low-rate 0.015; high-rate 0.601.\n"
        )

        spec = compact_distribution_prompt_spec(guide)

        self.assertIn("Training-only calibration", spec)
        self.assertIn("Overall survival rate: 0.288", spec)
        self.assertIn('"p_survive":0.0', spec)
        self.assertIn('"confidence":0.0', spec)
        self.assertNotIn("h1_domain_fit_score", spec)
        self.assertNotIn("```", spec)

    def test_compact_base_prompt_spec_uses_no_distribution_calibration(self) -> None:
        spec = compact_base_prompt_spec()

        self.assertIn("p_survive", spec)
        self.assertIn("h5_reviewed_pr_ratio", spec)
        self.assertNotIn("h2_dominance_duration", spec)
        self.assertNotIn("h5_shared_module_ratio", spec)
        self.assertNotIn("Training-only calibration", spec)
        self.assertNotIn("h1_domain_fit_score", spec)

    def test_build_distribution_prompt_spec_does_not_append_base_prompt(self) -> None:
        train = pd.DataFrame(
            {
                "repo_full_name": ["r1", "r2", "r3", "r4"],
                "survived_2025": [0, 0, 1, 1],
                "h1_is_match": [0, 0, 1, 1],
            }
        )

        guide_path = "/tmp/rq3_test_compact_guide.md"
        prompt_path = "/tmp/rq3_test_compact_prompt.md"
        spec = build_distribution_prompt_spec(
            "Base prompt with h1_domain_fit_score.",
            train,
            guide_output=__import__("pathlib").Path(guide_path),
            prompt_output=__import__("pathlib").Path(prompt_path),
            max_features=1,
        )

        self.assertIn("Training-only calibration", spec)
        self.assertNotIn("Base prompt", spec)
        self.assertNotIn("h1_domain_fit_score", spec)
        self.assertIn("Training-only calibration", __import__("pathlib").Path(prompt_path).read_text(encoding="utf-8"))

    def test_stratified_fewshot_examples_balances_labels(self) -> None:
        train = pd.DataFrame(
            {
                "repo_full_name": [f"r{i}" for i in range(20)],
                "survived_2025": [0] * 12 + [1] * 8,
                "h1_is_match": [0, 1] * 10,
            }
        )

        examples = stratified_fewshot_examples(train, shots=8, random_state=7)

        self.assertEqual(len(examples), 8)
        self.assertEqual(examples["survived_2025"].value_counts().to_dict(), {0: 4, 1: 4})

    def test_labeled_example_payload_includes_label_meaning(self) -> None:
        row = pd.Series(
            {
                "repo_full_name": "org/example",
                "company_name": "Acme",
                "survived_2025": 1,
                "h1_is_match": 1,
                "h5_reviewed_pr_ratio": 0.8,
            }
        )

        payload = labeled_example_payload(row, 3, ["h1_is_match", "h5_reviewed_pr_ratio"])

        self.assertEqual(payload["project_id"], 3)
        self.assertEqual(payload["survived_2025"], 1)
        self.assertIn("1=survived", payload["label_meaning"])
        self.assertNotIn("survived_2025", payload["features"])

    def test_build_fewshot_prompt_spec_writes_examples_and_prompt(self) -> None:
        examples = pd.DataFrame(
            {
                "repo_full_name": ["dead/repo", "alive/repo"],
                "company_name": ["A", "B"],
                "survived_2025": [0, 1],
                "h1_is_match": [0, 1],
                "h5_reviewed_pr_ratio": [0.0, 0.7],
            }
        )
        examples_path = __import__("pathlib").Path("/tmp/rq3_test_fewshot_examples.csv")
        prompt_path = __import__("pathlib").Path("/tmp/rq3_test_fewshot_prompt.md")

        spec = build_fewshot_prompt_spec(
            "Predict with Training-only calibration.",
            examples,
            examples_output=examples_path,
            prompt_output=prompt_path,
            feature_limit=20,
        )

        self.assertIn("Few-shot training examples", spec)
        self.assertIn('"y":0', spec)
        self.assertIn('"y":1', spec)
        self.assertIn('"p_survive":0.0', spec)
        self.assertTrue(examples_path.exists())
        self.assertTrue(prompt_path.exists())

    def test_build_fewshot_only_prompt_spec_excludes_distribution_calibration(self) -> None:
        examples = pd.DataFrame(
            {
                "repo_full_name": ["dead/repo", "alive/repo"],
                "company_name": ["A", "B"],
                "survived_2025": [0, 1],
                "h1_is_match": [0, 1],
                "h5_reviewed_pr_ratio": [0.0, 0.7],
            }
        )
        examples_path = __import__("pathlib").Path("/tmp/rq3_test_fewshot_only_examples.csv")
        prompt_path = __import__("pathlib").Path("/tmp/rq3_test_fewshot_only_prompt.md")

        spec = build_fewshot_only_prompt_spec(
            examples,
            examples_output=examples_path,
            prompt_output=prompt_path,
            feature_limit=20,
        )

        self.assertIn("Few-shot training examples", spec)
        self.assertIn('"y":0', spec)
        self.assertIn('"y":1', spec)
        self.assertIn('"p_survive":0.0', spec)
        self.assertNotIn("h2_dominance_duration", spec)
        self.assertNotIn("h5_shared_module_ratio", spec)
        self.assertNotIn("Training-only calibration", spec)
        self.assertTrue(examples_path.exists())
        self.assertTrue(prompt_path.exists())


if __name__ == "__main__":
    unittest.main()
