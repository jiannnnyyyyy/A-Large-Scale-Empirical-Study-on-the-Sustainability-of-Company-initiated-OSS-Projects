#!/usr/bin/env python3
"""Company-level robustness analyses for the temporal landmark RQ3 rerun.

This script uses the already-built temporally valid features (12/24/36 months)
and the best company-grouped model for each window.  It produces:

* leave-one-company-out predictions and metrics;
* per-company metrics for the existing grouped OOF predictions and LOO results;
* company-cluster bootstrap intervals for pooled and macro-company metrics;
* a compact Markdown report suitable for the rebuttal supplement.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]  # .../analyse1/RQ3
MODEL_DIR = ROOT / "1"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(MODEL_DIR))
import rq3_project_level_modeling as models  # noqa: E402


RUNNER_PATH = ROOT / "rq3_corrected_label_experiment.py"
spec = importlib.util.spec_from_file_location("rq3_corrected_runner", RUNNER_PATH)
runner = importlib.util.module_from_spec(spec)
assert spec and spec.loader
spec.loader.exec_module(runner)


OUT = HERE
FEATURES = OUT / "features.csv"
OOF = OUT / "rq3_early_landmark_oof_predictions.csv"
BEST = OUT / "best_models.csv"
SEED = 42
# Company-cluster bootstrap replicates for 95% intervals.
BOOTSTRAPS = 2000


def metric_values(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    result = {
        "n": float(len(y)),
        "positive": float(y.sum()),
        "negative": float((1 - y).sum()),
        "roc_auc": np.nan,
        "pr_auc": np.nan,
        "brier": np.nan,
    }
    if len(np.unique(y)) > 1:
        result["roc_auc"] = float(roc_auc_score(y, p))
        result["pr_auc"] = float(average_precision_score(y, p))
    if len(y):
        result["brier"] = float(brier_score_loss(y, p))
    return result


def ci(values: list[float]) -> tuple[float, float]:
    clean = np.asarray([v for v in values if np.isfinite(v)], dtype=float)
    if len(clean) < 2:
        return np.nan, np.nan
    return float(np.quantile(clean, 0.025)), float(np.quantile(clean, 0.975))


def company_rows(pred: pd.DataFrame, source: str, window: int, model: str) -> list[dict]:
    rows: list[dict] = []
    for company, frame in pred.groupby("company_name", sort=True):
        y = frame["y_true"].to_numpy(dtype=int)
        p = frame["p_active"].to_numpy(dtype=float)
        row = metric_values(y, p)
        row.update(source=source, window_months=window, model=model,
                   company_name=company)
        rows.append(row)
    return rows


def bootstrap_metrics(pred: pd.DataFrame, source: str, window: int, model: str,
                      rng: np.random.Generator) -> list[dict]:
    companies = sorted(pred.company_name.unique())
    company_values = {}
    for company in companies:
        frame = pred[pred.company_name == company]
        company_values[company] = metric_values(
            frame.y_true.to_numpy(int), frame.p_active.to_numpy(float)
        )
    pooled = {"roc_auc": [], "pr_auc": [], "brier": []}
    macro = {"roc_auc": [], "pr_auc": [], "brier": []}
    for _ in range(BOOTSTRAPS):
        sampled = rng.choice(companies, size=len(companies), replace=True)
        pieces = []
        for company in sampled:
            pieces.append(pred[pred.company_name == company])
        boot = pd.concat(pieces, ignore_index=True)
        vals = metric_values(boot.y_true.to_numpy(int), boot.p_active.to_numpy(float))
        for key in pooled:
            pooled[key].append(vals[key])
        # Macro-company bootstrap: resample company-level metrics with the
        # same sampled company IDs. AUC/PR-AUC omit companies with one class;
        # Brier remains defined for every company.
        company_vals = [company_values[c] for c in sampled]
        for key in macro:
            eligible = [x[key] for x in company_vals if np.isfinite(x[key])]
            macro[key].append(float(np.mean(eligible)) if eligible else np.nan)
    # Point estimates are computed on the original predictions, not as the
    # average of bootstrap replicates.
    pooled_point = metric_values(pred.y_true.to_numpy(int), pred.p_active.to_numpy(float))
    original_company_values = list(company_values.values())
    rows = []
    for level, values in (("pooled", pooled), ("macro_company", macro)):
        for metric, vals in values.items():
            lo, hi = ci(vals)
            if level == "pooled":
                estimate = pooled_point[metric]
            else:
                eligible = [x[metric] for x in original_company_values if np.isfinite(x[metric])]
                estimate = float(np.mean(eligible)) if eligible else np.nan
            rows.append(dict(source=source, window_months=window, model=model,
                             aggregation=level, metric=metric,
                             estimate=estimate, ci95_low=lo,
                             ci95_high=hi, bootstrap_reps=BOOTSTRAPS,
                             bootstrap_unit="company"))
    return rows


def build_loo(features: pd.DataFrame, best: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    predictions: list[dict] = []
    fold_metrics: list[dict] = []
    for _, selected in best.iterrows():
        window = int(selected.window_months)
        model_name = str(selected.model)
        frame = features[features.window_months == window].reset_index(drop=True)
        columns = runner.IDS  # only used to make the exclusion below explicit
        feature_cols = [c for c in frame.columns if c not in runner.IDS]
        y = frame.label_corrected.to_numpy(dtype=int)
        registry = models.model_registry(SEED, frame, feature_cols)
        for fold, company in enumerate(sorted(frame.company_name.unique()), start=1):
            train = frame.company_name != company
            test = ~train
            train_frame = frame.loc[train].reset_index(drop=True)
            test_frame = frame.loc[test].reset_index(drop=True)
            y_train = train_frame.label_corrected.to_numpy(dtype=int)
            if model_name in models.DEEP_MODELS:
                prob, details = runner.deep_prediction(
                    model_name, train_frame, test_frame, feature_cols, SEED + fold
                )
            else:
                prob = models.fit_predict_model(
                    registry[model_name], train_frame[feature_cols], y_train,
                    test_frame[feature_cols]
                )
            y_test = test_frame.label_corrected.to_numpy(dtype=int)
            vals = metric_values(y_test, prob)
            fold_metrics.append(dict(window_months=window, model=model_name,
                                     held_out_company=company, fold=fold,
                                     **vals))
            for i, (_, row) in enumerate(test_frame.iterrows()):
                predictions.append(dict(repo_full_name=row.repo_full_name,
                                        company_name=company,
                                        window_months=window, model=model_name,
                                        fold=fold, y_true=int(y_test[i]),
                                        p_active=float(prob[i])))
    return pd.DataFrame(predictions), pd.DataFrame(fold_metrics)


def main() -> None:
    features = pd.read_csv(FEATURES)
    oof = pd.read_csv(OOF)
    best = pd.read_csv(BEST)
    best = best[best.protocol == "company_grouped"].copy()
    # The grouped best model is selected a priori from the existing temporal
    # landmark evaluation: one model per window.
    loo_pred_path = OUT / "leave_one_company_out_predictions.csv"
    loo_fold_path = OUT / "leave_one_company_out_fold_metrics.csv"
    if loo_pred_path.exists() and loo_fold_path.exists():
        loo_pred = pd.read_csv(loo_pred_path)
        loo_fold = pd.read_csv(loo_fold_path)
    else:
        loo_pred, loo_fold = build_loo(features, best)
        loo_pred.to_csv(loo_pred_path, index=False)
        loo_fold.to_csv(loo_fold_path, index=False)

    company_metrics: list[dict] = []
    uncertainty: list[dict] = []
    rng = np.random.default_rng(SEED)
    for _, selected in best.iterrows():
        window = int(selected.window_months)
        model_name = str(selected.model)
        current = oof[(oof.window_months == window) &
                      (oof.protocol == "company_grouped") &
                      (oof.model == model_name)].copy()
        current = current.rename(columns={"y_true_corrected": "y_true",
                                          "p_active_corrected": "p_active"})
        loo = loo_pred[(loo_pred.window_months == window) &
                       (loo_pred.model == model_name)].copy()
        company_metrics.extend(company_rows(current, "five_fold_grouped_oof", window, model_name))
        company_metrics.extend(company_rows(loo, "leave_one_company_out", window, model_name))
        uncertainty.extend(bootstrap_metrics(current, "five_fold_grouped_oof", window, model_name, rng))
        uncertainty.extend(bootstrap_metrics(loo, "leave_one_company_out", window, model_name, rng))

    pd.DataFrame(company_metrics).to_csv(OUT / "company_level_performance.csv", index=False)
    pd.DataFrame(uncertainty).to_csv(OUT / "uncertainty_intervals.csv", index=False)

    lines = ["# Company-level robustness for temporally valid RQ3", "",
             "Features use only the first 12, 24, or 36 months after project creation. "
             "LOO models use the best company-grouped model selected in the corresponding "
             "five-fold temporal landmark evaluation.", "",
             "## Selected grouped models", "",
             "| Window | Model | Five-fold pooled AUC | Five-fold fold mean ± SD |",
             "|---:|---|---:|---:|"]
    fold = pd.read_csv(OUT / "fold_metrics.csv")
    for _, selected in best.iterrows():
        w, m = int(selected.window_months), str(selected.model)
        vals = fold[(fold.window_months == w) & (fold.protocol == "company_grouped") & (fold.model == m)].roc_auc
        lines.append(f"| {w} months | {m} | {selected.roc_auc:.3f} | {vals.mean():.3f} ± {vals.std(ddof=1):.3f} |")
    lines += ["", "## Notes", "",
              f"Bootstrap intervals resample companies with replacement ({BOOTSTRAPS} replicates). "
              "Per-company AUC is undefined when a company contains only one outcome class; "
              "such values are reported as NA."]
    (OUT / "company_robustness_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote leave_one_company_out_predictions.csv")
    print("wrote leave_one_company_out_fold_metrics.csv")
    print("wrote company_level_performance.csv")
    print("wrote uncertainty_intervals.csv")
    print("wrote company_robustness_report.md")


if __name__ == "__main__":
    main()
