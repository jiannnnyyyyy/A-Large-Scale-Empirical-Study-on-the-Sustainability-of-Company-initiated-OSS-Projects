#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""SHAP analysis for the RQ3 project-level HistGradientBoosting model."""

from __future__ import annotations

import argparse
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pandas as pd

from rq3_project_level_modeling import DEFAULT_FEATURES, LABEL_COL, feature_columns, model_registry


RQ3_PROJECT_DIR = Path("<PROJECT_ROOT>/analyse1/RQ3/1")
DEFAULT_OUTDIR = RQ3_PROJECT_DIR / "shap_histgb"

PUBLICATION_RCPARAMS = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "Liberation Serif", "Nimbus Roman", "DejaVu Serif"],
    "font.weight": "bold",
    "font.size": 10,
    "axes.labelweight": "bold",
    "axes.titleweight": "bold",
    "axes.spines.right": False,
    "axes.spines.top": False,
    "axes.linewidth": 1.2,
    "legend.frameon": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
}

PALETTE = {
    "blue_main": "#0F4D92",
    "blue_secondary": "#3775BA",
    "neutral": "#CFCECE",
    "dark": "#272727",
}

EXCLUDED_PLOT_FEATURES = {"h5_shared_module_ratio"}

FEATURE_LABELS = {
    "h1_is_match": "H1 domain fit",
    "h2_dominance_duration": "H2 dominance duration",
    "h2_dominance_share": "H2 dominance share",
    "h4_collaboration_company_total": "H4 collaborating companies",
    "h5_doc_transparency_score": "H5 documentation transparency",
    "h5_issue_comment_ratio": "H5 issue discussion ratio",
    "h5_pr_comment_ratio": "H5 PR discussion ratio",
    "h5_reviewed_pr_ratio": "H5 reviewed PR ratio",
    "h5_shared_module_ratio": "H5 shared module ratio",
    "h3_motivation_category__economic": "H3 economic motivation",
    "h3_motivation_category__social": "H3 social motivation",
    "h3_motivation_category__technological": "H3 technological motivation",
    "h3_motivation_subcategory__E1": "H3 E1 motivation",
    "h3_motivation_subcategory__E2": "H3 E2 motivation",
    "h3_motivation_subcategory__E3": "H3 E3 motivation",
    "h3_motivation_subcategory__E4": "H3 E4 motivation",
    "h3_motivation_subcategory__E5": "H3 E5 motivation",
    "h3_motivation_subcategory__S1": "H3 S1 motivation",
    "h3_motivation_subcategory__S2": "H3 S2 motivation",
    "h3_motivation_subcategory__S3": "H3 S3 motivation",
    "h3_motivation_subcategory__S4": "H3 S4 motivation",
    "h3_motivation_subcategory__T1": "H3 T1 motivation",
    "h3_motivation_subcategory__T2": "H3 T2 motivation",
    "h3_motivation_subcategory__T3": "H3 T3 motivation",
}


def clean_feature_label(name: str) -> str:
    """Remove sklearn transformer prefixes from a feature name."""
    if "__" in name and name.split("__", 1)[0] in {"num", "cat"}:
        return name.split("__", 1)[1]
    return name


def display_label(name: str) -> str:
    """Return a paper-readable label for an RQ3 feature."""
    return FEATURE_LABELS.get(clean_feature_label(name), clean_feature_label(name))


def filter_plot_features(table: pd.DataFrame) -> pd.DataFrame:
    """Remove features that should be omitted from paper figures."""
    if "feature" not in table.columns:
        return table.copy()
    mask = ~table["feature"].map(clean_feature_label).isin(EXCLUDED_PLOT_FEATURES)
    return table.loc[mask].reset_index(drop=True)


def feature_names_from_preprocessor(preprocessor: object, original_columns: list[str]) -> list[str]:
    """Get transformed feature names, falling back to original columns."""
    if hasattr(preprocessor, "get_feature_names_out"):
        return [clean_feature_label(str(name)) for name in preprocessor.get_feature_names_out(original_columns)]
    return [clean_feature_label(name) for name in original_columns]


def aggregate_shap_by_feature(
    shap_values: np.ndarray,
    feature_values: np.ndarray,
    transformed_names: list[str],
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Aggregate transformed SHAP columns back to original feature names.

    The current H1-H5 feature table is numeric after one-hot encoding, so this
    usually only strips the ``num__`` prefix. The aggregation is kept explicit
    so the script remains correct if a future feature introduces categorical
    one-hot columns through the sklearn preprocessor.
    """
    grouped: OrderedDict[str, list[int]] = OrderedDict()
    for idx, raw_name in enumerate(transformed_names):
        grouped.setdefault(clean_feature_label(raw_name), []).append(idx)

    aggregated_shap = []
    aggregated_values = []
    names = []
    for name, indices in grouped.items():
        index_array = np.asarray(indices, dtype=int)
        aggregated_shap.append(shap_values[:, index_array].sum(axis=1))
        aggregated_values.append(feature_values[:, index_array].mean(axis=1))
        names.append(name)

    return np.column_stack(aggregated_shap), np.column_stack(aggregated_values), names


def compute_importance_table(shap_values: np.ndarray, feature_names: list[str]) -> pd.DataFrame:
    rows = []
    for idx, feature in enumerate(feature_names):
        values = shap_values[:, idx]
        rows.append(
            {
                "feature": feature,
                "label": display_label(feature),
                "mean_abs_shap": float(np.mean(np.abs(values))),
                "mean_shap": float(np.mean(values)),
                "median_abs_shap": float(np.median(np.abs(values))),
            }
        )
    table = pd.DataFrame(rows).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    table.insert(0, "rank", np.arange(1, len(table) + 1))
    return table


def compute_direction_summary(
    shap_values: np.ndarray,
    feature_values: np.ndarray,
    feature_names: list[str],
    max_display: int = 15,
) -> pd.DataFrame:
    importance = compute_importance_table(shap_values, feature_names).head(max_display)
    rows = []
    for _, row in importance.iterrows():
        feature = str(row["feature"])
        idx = feature_names.index(feature)
        values = feature_values[:, idx].astype(float)
        shap_col = shap_values[:, idx].astype(float)
        finite = np.isfinite(values) & np.isfinite(shap_col)
        values = values[finite]
        shap_col = shap_col[finite]
        if len(values) == 0:
            continue

        unique_values = np.unique(values)
        if len(unique_values) <= 2:
            low_mask = values == unique_values.min()
            high_mask = values == unique_values.max()
            low_threshold = float(unique_values.min())
            high_threshold = float(unique_values.max())
        else:
            low_threshold = float(np.nanquantile(values, 0.25))
            high_threshold = float(np.nanquantile(values, 0.75))
            low_mask = values <= low_threshold
            high_mask = values >= high_threshold

        low_mean = float(np.mean(shap_col[low_mask])) if np.any(low_mask) else float("nan")
        high_mean = float(np.mean(shap_col[high_mask])) if np.any(high_mask) else float("nan")
        delta = high_mean - low_mean
        if np.isnan(delta):
            direction = "insufficient variation"
        elif delta > 1e-6:
            direction = "higher feature values increase predicted survival"
        elif delta < -1e-6:
            direction = "higher feature values decrease predicted survival"
        else:
            direction = "no clear monotonic direction"

        rows.append(
            {
                "rank": int(row["rank"]),
                "feature": feature,
                "label": display_label(feature),
                "mean_abs_shap": float(row["mean_abs_shap"]),
                "low_value_threshold": low_threshold,
                "high_value_threshold": high_threshold,
                "low_n": int(np.sum(low_mask)),
                "high_n": int(np.sum(high_mask)),
                "low_mean_shap": low_mean,
                "high_mean_shap": high_mean,
                "high_minus_low_mean_shap": float(delta),
                "direction": direction,
            }
        )
    return pd.DataFrame(rows)


def configure_matplotlib() -> None:
    import matplotlib.pyplot as plt

    plt.rcParams.update(PUBLICATION_RCPARAMS)


def apply_bold_times_style(fig: object) -> None:
    """Force Times-style bold text after third-party plotting calls."""
    from matplotlib.text import Text

    for text in fig.findobj(match=Text):
        text.set_fontfamily("serif")
        text.set_fontweight("bold")


def save_importance_bar(importance: pd.DataFrame, outdir: Path, max_display: int = 15) -> None:
    import matplotlib.pyplot as plt

    configure_matplotlib()
    plot_data = filter_plot_features(importance).head(max_display).iloc[::-1]
    height = max(3.2, 0.28 * len(plot_data) + 1.0)
    fig, ax = plt.subplots(figsize=(6.6, height))
    y = np.arange(len(plot_data))
    ax.barh(
        y,
        plot_data["mean_abs_shap"],
        color=PALETTE["blue_secondary"],
        edgecolor=PALETTE["dark"],
        linewidth=0.6,
    )
    ax.set_yticks(y)
    ax.set_yticklabels(plot_data["label"])
    ax.set_xlabel("Mean |SHAP value| for survival probability")
    ax.set_ylabel("")
    ax.grid(axis="x", color=PALETTE["neutral"], linewidth=0.6, alpha=0.65)
    ax.set_axisbelow(True)
    ax.margins(x=0.02)
    apply_bold_times_style(fig)
    fig.tight_layout(pad=1.2)
    fig.savefig(outdir / "rq3_histgb_shap_bar.pdf", bbox_inches="tight")
    fig.savefig(outdir / "rq3_histgb_shap_bar.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def save_beeswarm(
    shap_values: np.ndarray,
    feature_values: np.ndarray,
    feature_names: list[str],
    expected_value: float,
    outdir: Path,
    max_display: int = 15,
) -> None:
    import matplotlib.pyplot as plt
    import shap

    configure_matplotlib()
    keep_indices = [
        idx for idx, name in enumerate(feature_names) if clean_feature_label(name) not in EXCLUDED_PLOT_FEATURES
    ]
    shap_values = shap_values[:, keep_indices]
    feature_values = feature_values[:, keep_indices]
    filtered_names = [feature_names[idx] for idx in keep_indices]
    readable_names = [display_label(name) for name in filtered_names]
    base_values = np.full(shap_values.shape[0], float(expected_value))
    explanation = shap.Explanation(
        values=shap_values,
        base_values=base_values,
        data=feature_values,
        feature_names=readable_names,
    )
    plt.figure(figsize=(7.2, max(4.5, 0.32 * max_display + 1.2)))
    shap.plots.beeswarm(
        explanation,
        max_display=max_display,
        show=False,
        color_bar_label="Feature value",
    )
    ax = plt.gca()
    ax.set_xlabel("SHAP value for survival probability")
    fig = plt.gcf()
    apply_bold_times_style(fig)
    fig.tight_layout(pad=1.2)
    fig.savefig(outdir / "rq3_histgb_shap_beeswarm.pdf", bbox_inches="tight")
    fig.savefig(outdir / "rq3_histgb_shap_beeswarm.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def write_report(
    outdir: Path,
    features: pd.DataFrame,
    importance: pd.DataFrame,
    direction: pd.DataFrame,
    expected_value: float,
    additivity_mae: float,
    background_size: int,
) -> None:
    top_importance = importance.head(10)
    top_direction = direction.head(10)
    lines = [
        "# RQ3 HistGB SHAP 可解释性分析",
        "",
        "## 方法",
        "",
        f"- 解释对象：全量训练的 HistGradientBoosting survival prediction 模型。",
        f"- 数据：`rq3_project_level_features.csv`，共 {len(features)} 个项目，"
        f"其中存活项目 {int(features[LABEL_COL].sum())} 个，未存活项目 {int((1 - features[LABEL_COL]).sum())} 个。",
        "- 特征：仅包含 RQ3 当前设定的 H1-H5 项目层级变量，不包含时间窗口变量和额外活跃规模变量。",
        f"- SHAP 设置：TreeExplainer，`model_output='probability'`，"
        f"使用 {background_size} 个项目作为 interventional background。",
        f"- 基准预测存活概率 expected value 为 {expected_value:.4f}；"
        f"SHAP 加和与模型预测概率之间的平均绝对误差为 {additivity_mae:.6f}。",
        "- 解释方向：正 SHAP 值表示该特征把预测推向“项目存活”，负 SHAP 值表示推向“项目未存活”。",
        "",
        "## 全局重要性",
        "",
        "| rank | feature | mean(|SHAP|) | mean SHAP |",
        "| --- | --- | ---: | ---: |",
    ]
    for _, row in top_importance.iterrows():
        lines.append(
            f"| {int(row['rank'])} | {row['label']} | {row['mean_abs_shap']:.4f} | {row['mean_shap']:.4f} |"
        )
    lines.extend(
        [
            "",
            "## 方向性解释",
            "",
            "| rank | feature | high-low mean SHAP | interpretation |",
            "| --- | --- | ---: | --- |",
        ]
    )
    for _, row in top_direction.iterrows():
        lines.append(
            f"| {int(row['rank'])} | {row['label']} | "
            f"{row['high_minus_low_mean_shap']:.4f} | {row['direction']} |"
        )
    lines.extend(
        [
            "",
            "## 输出文件",
            "",
            "- `rq3_histgb_shap_importance.csv`：全部特征的 mean(|SHAP|) 排名。",
            "- `rq3_histgb_shap_direction.csv`：重要特征的高/低取值方向性摘要。",
            "- `rq3_histgb_shap_values.csv`：每个项目、每个特征的 SHAP 值。",
            "- `rq3_histgb_shap_bar.pdf/png`：论文用全局重要性条形图。",
            "- `rq3_histgb_shap_beeswarm.pdf/png`：论文用 SHAP beeswarm 图。",
            "",
            "## 论文表述建议",
            "",
            "可以将 HistGB 的 SHAP 结果作为 RQ3 的模型解释证据："
            "全局重要性回答“哪些假设变量最影响预测”，beeswarm 图回答“变量取值如何把项目推向存活或未存活”。"
            "由于 SHAP 值是在概率空间中计算，图中横轴可以直接理解为对预测存活概率的边际贡献。",
            "",
        ]
    )
    (outdir / "rq3_histgb_shap_report.md").write_text("\n".join(lines), encoding="utf-8")


def run_histgb_shap(
    features_path: Path = DEFAULT_FEATURES,
    outdir: Path = DEFAULT_OUTDIR,
    random_state: int = 42,
    background_size: int = 200,
    max_display: int = 15,
) -> dict[str, Path]:
    import shap

    features = pd.read_csv(features_path)
    columns = feature_columns(features)
    y = features[LABEL_COL].astype(int).to_numpy()

    pipeline = model_registry(random_state, features, columns)["histgb"]
    pipeline.fit(features[columns], y)

    preprocessor = pipeline.named_steps["prep"]
    model = pipeline.named_steps["model"]
    transformed = preprocessor.transform(features[columns])
    transformed = np.asarray(transformed, dtype=float)
    transformed_names = feature_names_from_preprocessor(preprocessor, columns)

    rng = np.random.default_rng(random_state)
    bg_n = min(int(background_size), len(transformed))
    background_idx = rng.choice(len(transformed), size=bg_n, replace=False)
    masker = shap.maskers.Independent(transformed[background_idx], max_samples=bg_n)
    explainer = shap.TreeExplainer(
        model,
        data=masker,
        feature_perturbation="interventional",
        model_output="probability",
    )
    shap_values = explainer.shap_values(transformed)
    if isinstance(shap_values, list):
        shap_values = shap_values[-1]
    shap_values = np.asarray(shap_values, dtype=float)
    expected_value = float(np.asarray(explainer.expected_value).ravel()[-1])

    aggregated_shap, aggregated_values, aggregated_names = aggregate_shap_by_feature(
        shap_values,
        transformed,
        transformed_names,
    )
    importance = compute_importance_table(aggregated_shap, aggregated_names)
    direction = compute_direction_summary(
        aggregated_shap,
        aggregated_values,
        aggregated_names,
        max_display=max_display,
    )
    probabilities = pipeline.predict_proba(features[columns])[:, 1]
    shap_sum = expected_value + aggregated_shap.sum(axis=1)
    additivity_mae = float(np.mean(np.abs(shap_sum - probabilities)))

    outdir.mkdir(parents=True, exist_ok=True)
    importance_path = outdir / "rq3_histgb_shap_importance.csv"
    direction_path = outdir / "rq3_histgb_shap_direction.csv"
    values_path = outdir / "rq3_histgb_shap_values.csv"
    meta_path = outdir / "rq3_histgb_shap_model_metadata.csv"

    importance.to_csv(importance_path, index=False)
    direction.to_csv(direction_path, index=False)
    shap_frame = features[["repo_full_name", "company_name", LABEL_COL]].copy()
    for idx, name in enumerate(aggregated_names):
        shap_frame[f"shap__{name}"] = aggregated_shap[:, idx]
        shap_frame[f"value__{name}"] = aggregated_values[:, idx]
    shap_frame["histgb_p_survive"] = probabilities
    shap_frame["shap_expected_value"] = expected_value
    shap_frame["shap_sum_probability"] = shap_sum
    shap_frame.to_csv(values_path, index=False)
    pd.DataFrame(
        [
            {
                "model": "histgb",
                "n_projects": int(len(features)),
                "positive_survived": int(y.sum()),
                "background_size": int(bg_n),
                "expected_value_probability": expected_value,
                "additivity_mae": additivity_mae,
                "random_state": int(random_state),
            }
        ]
    ).to_csv(meta_path, index=False)

    save_importance_bar(importance, outdir, max_display=max_display)
    save_beeswarm(
        aggregated_shap,
        aggregated_values,
        aggregated_names,
        expected_value,
        outdir,
        max_display=max_display,
    )
    write_report(outdir, features, importance, direction, expected_value, additivity_mae, bg_n)

    return {
        "importance": importance_path,
        "direction": direction_path,
        "values": values_path,
        "metadata": meta_path,
        "bar_pdf": outdir / "rq3_histgb_shap_bar.pdf",
        "bar_png": outdir / "rq3_histgb_shap_bar.png",
        "beeswarm_pdf": outdir / "rq3_histgb_shap_beeswarm.pdf",
        "beeswarm_png": outdir / "rq3_histgb_shap_beeswarm.png",
        "report": outdir / "rq3_histgb_shap_report.md",
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run SHAP analysis for the RQ3 HistGB model.")
    parser.add_argument("--features", type=Path, default=DEFAULT_FEATURES)
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--background-size", type=int, default=200)
    parser.add_argument("--max-display", type=int, default=15)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    outputs = run_histgb_shap(
        features_path=args.features,
        outdir=args.outdir,
        random_state=args.random_state,
        background_size=args.background_size,
        max_display=args.max_display,
    )
    for name, path in outputs.items():
        print(f"wrote {name}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
