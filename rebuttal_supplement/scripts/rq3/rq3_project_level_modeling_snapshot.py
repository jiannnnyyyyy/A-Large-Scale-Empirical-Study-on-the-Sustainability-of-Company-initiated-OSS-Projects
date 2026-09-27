#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Train project-level RQ3 survival predictors on H1-H5 tabular features."""

from __future__ import annotations

import argparse
import copy
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


try:
    import torch
    from torch import nn
except Exception:  # pragma: no cover - exercised only when torch is unavailable
    torch = None
    nn = None

try:
    from xgboost import XGBClassifier
except Exception:  # pragma: no cover - exercised only when xgboost is unavailable
    XGBClassifier = None


RQ3_PROJECT_DIR = Path("<PROJECT_ROOT>/analyse1/RQ3/1")
DEFAULT_FEATURES = RQ3_PROJECT_DIR / "rq3_project_level_features.csv"
DEFAULT_OUTDIR = RQ3_PROJECT_DIR

LABEL_COL = "survived_2025"
ID_COLS = {"repo_full_name", "company_name", "category", LABEL_COL}
EXCLUDED_FEATURE_COLS = {"h2_dominance_duration", "h5_shared_module_ratio"}
DEEP_MODELS = {"deep_resmlp", "deep_attentive_mlp", "deep_fttransformer"}
XGBOOST_MODELS = {"xgboost"}


def parse_list(value: str) -> tuple[str, ...]:
    return tuple(part.strip() for part in value.split(",") if part.strip())


def feature_columns(frame: pd.DataFrame) -> list[str]:
    return [col for col in frame.columns if col not in ID_COLS and col not in EXCLUDED_FEATURE_COLS]


def build_preprocessor(frame: pd.DataFrame, columns: list[str], scale_numeric: bool) -> ColumnTransformer:
    categorical = [col for col in columns if frame[col].dtype == object]
    numeric = [col for col in columns if col not in categorical]
    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))
    return ColumnTransformer(
        [
            ("num", Pipeline(numeric_steps), numeric),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                categorical,
            ),
        ],
        remainder="drop",
    )


def model_registry(random_state: int, frame: pd.DataFrame, columns: list[str]) -> dict[str, object]:
    pre_scaled = build_preprocessor(frame, columns, scale_numeric=True)
    pre_tree = build_preprocessor(frame, columns, scale_numeric=False)
    registry = {
        "dummy": DummyClassifier(strategy="prior"),
        "logreg": Pipeline(
            [
                ("prep", pre_scaled),
                (
                    "model",
                    LogisticRegression(
                        penalty="elasticnet",
                        solver="saga",
                        l1_ratio=0.5,
                        C=1.0,
                        class_weight="balanced",
                        max_iter=5000,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "rf": Pipeline(
            [
                ("prep", pre_tree),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=500,
                        min_samples_leaf=2,
                        class_weight="balanced_subsample",
                        random_state=random_state,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "extratrees": Pipeline(
            [
                ("prep", pre_tree),
                (
                    "model",
                    ExtraTreesClassifier(
                        n_estimators=500,
                        min_samples_leaf=2,
                        class_weight="balanced",
                        random_state=random_state,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "histgb": Pipeline(
            [
                ("prep", pre_tree),
                (
                    "model",
                    HistGradientBoostingClassifier(
                        max_iter=300,
                        learning_rate=0.05,
                        l2_regularization=0.1,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
    }
    if XGBClassifier is not None:
        registry["xgboost"] = Pipeline(
            [
                ("prep", pre_tree),
                (
                    "model",
                    XGBClassifier(
                        n_estimators=500,
                        max_depth=3,
                        learning_rate=0.03,
                        subsample=0.85,
                        colsample_bytree=0.85,
                        reg_lambda=1.0,
                        reg_alpha=0.0,
                        objective="binary:logistic",
                        eval_metric="logloss",
                        random_state=random_state,
                        n_jobs=-1,
                    ),
                ),
            ]
        )
    return registry


def safe_metric(func, y_true: np.ndarray, values: np.ndarray) -> float:
    try:
        return float(func(y_true, values))
    except Exception:
        return float("nan")


def metrics_row(y_true: np.ndarray, p_survive: np.ndarray, protocol: str, model: str) -> dict[str, object]:
    pred = (p_survive >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "protocol": protocol,
        "model": model,
        "n": int(len(y_true)),
        "positive_survived": int(y_true.sum()),
        "roc_auc": safe_metric(roc_auc_score, y_true, p_survive),
        "pr_auc": safe_metric(average_precision_score, y_true, p_survive),
        "brier": safe_metric(brier_score_loss, y_true, p_survive),
        "accuracy": safe_metric(accuracy_score, y_true, pred),
        "balanced_accuracy": safe_metric(balanced_accuracy_score, y_true, pred),
        "precision": safe_metric(lambda a, b: precision_score(a, b, zero_division=0), y_true, pred),
        "recall": safe_metric(lambda a, b: recall_score(a, b, zero_division=0), y_true, pred),
        "f1": safe_metric(lambda a, b: f1_score(a, b, zero_division=0), y_true, pred),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def split_iterator(frame: pd.DataFrame, protocol: str, n_splits: int, random_state: int):
    y = frame[LABEL_COL].astype(int).to_numpy()
    min_class = int(pd.Series(y).value_counts().min())
    folds = max(2, min(int(n_splits), min_class))
    if protocol == "stratified":
        splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=random_state)
        return splitter.split(frame, y)
    if protocol == "company_grouped":
        groups = frame["company_name"].fillna("").astype(str).to_numpy()
        folds = max(2, min(folds, len(set(groups))))
        splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=random_state)
        return splitter.split(frame, y, groups)
    raise ValueError(f"unknown protocol: {protocol}")


def fit_predict_model(model: object, x_train: pd.DataFrame, y_train: np.ndarray, x_test: pd.DataFrame) -> np.ndarray:
    estimator = clone(model)
    estimator.fit(x_train, y_train)
    if hasattr(estimator, "predict_proba"):
        return estimator.predict_proba(x_test)[:, 1]
    if hasattr(estimator, "decision_function"):
        score = estimator.decision_function(x_test)
        return 1.0 / (1.0 + np.exp(-score))
    return estimator.predict(x_test).astype(float)


class ResidualBlock(nn.Module):
    def __init__(self, dim: int, dropout: float) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class ResidualMLPClassifier(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 96, depth: int = 3, dropout: float = 0.15) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            *[ResidualBlock(hidden_dim, dropout) for _ in range(depth)],
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class AttentiveMLPClassifier(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 96, dropout: float = 0.15) -> None:
        super().__init__()
        self.gate = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, input_dim),
            nn.Sigmoid(),
        )
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            ResidualBlock(hidden_dim, dropout),
            ResidualBlock(hidden_dim, dropout),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x * self.gate(x)).squeeze(-1)


class FTTransformerClassifier(nn.Module):
    def __init__(
        self,
        input_dim: int,
        token_dim: int = 32,
        depth: int = 2,
        heads: int = 4,
        dropout: float = 0.10,
    ) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(input_dim, token_dim) * 0.02)
        self.bias = nn.Parameter(torch.zeros(input_dim, token_dim))
        self.cls = nn.Parameter(torch.zeros(1, 1, token_dim))
        layer = nn.TransformerEncoderLayer(
            d_model=token_dim,
            nhead=heads,
            dim_feedforward=token_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=depth)
        self.head = nn.Sequential(nn.LayerNorm(token_dim), nn.Linear(token_dim, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = x.unsqueeze(-1) * self.weight.unsqueeze(0) + self.bias.unsqueeze(0)
        cls = self.cls.expand(x.shape[0], -1, -1)
        encoded = self.encoder(torch.cat([cls, tokens], dim=1))
        return self.head(encoded[:, 0]).squeeze(-1)


@dataclass
class DeepConfig:
    epochs: int = 80
    batch_size: int = 128
    lr: float = 1e-3
    weight_decay: float = 1e-4
    patience: int = 12
    val_fraction: float = 0.2
    device: str = "auto"


def set_torch_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_deep_model(model_name: str, input_dim: int) -> nn.Module:
    if model_name == "deep_resmlp":
        return ResidualMLPClassifier(input_dim)
    if model_name == "deep_attentive_mlp":
        return AttentiveMLPClassifier(input_dim)
    if model_name == "deep_fttransformer":
        return FTTransformerClassifier(input_dim)
    raise ValueError(f"unknown deep model: {model_name}")


def train_validation_indices(y: np.ndarray, random_state: int, val_fraction: float) -> tuple[np.ndarray, np.ndarray]:
    indices = np.arange(len(y))
    counts = pd.Series(y).value_counts()
    if len(y) >= 10 and len(counts) == 2 and int(counts.min()) >= 2:
        splitter = StratifiedShuffleSplit(n_splits=1, test_size=val_fraction, random_state=random_state)
        train_idx, val_idx = next(splitter.split(indices, y))
        return train_idx, val_idx
    return indices, indices


def deep_predict_proba(
    model_name: str,
    train_frame: pd.DataFrame,
    y_train: np.ndarray,
    test_frame: pd.DataFrame,
    columns: list[str],
    random_state: int,
    config: DeepConfig,
) -> np.ndarray:
    if torch is None:
        raise RuntimeError("PyTorch is required for deep tabular models")

    set_torch_seed(random_state)
    preprocessor = build_preprocessor(train_frame, columns, scale_numeric=True)
    x_train = preprocessor.fit_transform(train_frame[columns]).astype("float32")
    x_test = preprocessor.transform(test_frame[columns]).astype("float32")

    train_idx, val_idx = train_validation_indices(y_train, random_state, config.val_fraction)
    device_name = "cuda" if config.device == "auto" and torch.cuda.is_available() else config.device
    if device_name == "auto":
        device_name = "cpu"
    device = torch.device(device_name)

    model = make_deep_model(model_name, x_train.shape[1]).to(device)
    y_float = y_train.astype("float32")
    positives = max(float(y_float.sum()), 1.0)
    negatives = max(float(len(y_float) - y_float.sum()), 1.0)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([negatives / positives], device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)

    x_tensor = torch.tensor(x_train, dtype=torch.float32, device=device)
    y_tensor = torch.tensor(y_float, dtype=torch.float32, device=device)
    best_state = copy.deepcopy(model.state_dict())
    best_loss = float("inf")
    stale = 0

    for _epoch in range(int(config.epochs)):
        model.train()
        order = np.random.permutation(train_idx)
        for start in range(0, len(order), int(config.batch_size)):
            batch = order[start : start + int(config.batch_size)]
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x_tensor[batch]), y_tensor[batch])
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_loss = criterion(model(x_tensor[val_idx]), y_tensor[val_idx]).item()
        if val_loss < best_loss - 1e-5:
            best_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
        if stale >= int(config.patience):
            break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        logits = model(torch.tensor(x_test, dtype=torch.float32, device=device))
        prob = torch.sigmoid(logits).detach().cpu().numpy()
    return np.clip(prob.astype(float), 0.0, 1.0)


def run_project_level_models(
    features: pd.DataFrame,
    models: Iterable[str] = (
        "dummy",
        "logreg",
        "rf",
        "extratrees",
        "histgb",
        "xgboost",
        "deep_resmlp",
        "deep_attentive_mlp",
        "deep_fttransformer",
    ),
    protocols: Iterable[str] = ("stratified", "company_grouped"),
    n_splits: int = 5,
    random_state: int = 42,
    deep_epochs: int = 80,
    deep_batch_size: int = 128,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    features = features.reset_index(drop=True).copy()
    columns = feature_columns(features)
    y_all = features[LABEL_COL].astype(int).to_numpy()
    classical = model_registry(random_state, features, columns)
    selected = [name for name in models if name in classical or name in DEEP_MODELS]
    deep_config = DeepConfig(epochs=deep_epochs, batch_size=deep_batch_size)

    all_metrics: list[dict[str, object]] = []
    all_predictions: list[dict[str, object]] = []

    for protocol in protocols:
        for model_name in selected:
            if model_name in DEEP_MODELS and torch is None:
                continue
            oof = np.full(len(features), np.nan, dtype=float)
            fold_ids = np.full(len(features), -1, dtype=int)
            for fold, (train_idx, test_idx) in enumerate(
                split_iterator(features, protocol, n_splits, random_state),
                start=1,
            ):
                if model_name in DEEP_MODELS:
                    prob = deep_predict_proba(
                        model_name,
                        features.iloc[train_idx],
                        y_all[train_idx],
                        features.iloc[test_idx],
                        columns,
                        random_state + fold,
                        deep_config,
                    )
                else:
                    prob = fit_predict_model(
                        classical[model_name],
                        features.iloc[train_idx][columns],
                        y_all[train_idx],
                        features.iloc[test_idx][columns],
                    )
                oof[test_idx] = prob
                fold_ids[test_idx] = fold

            clean = ~np.isnan(oof)
            all_metrics.append(metrics_row(y_all[clean], oof[clean], protocol, model_name))
            for idx, prob in enumerate(oof):
                if np.isnan(prob):
                    continue
                all_predictions.append(
                    {
                        "repo_full_name": features.loc[idx, "repo_full_name"],
                        "company_name": features.loc[idx, "company_name"],
                        "protocol": protocol,
                        "model": model_name,
                        "fold": int(fold_ids[idx]),
                        "y_true_survived": int(y_all[idx]),
                        "p_survive": float(prob),
                    }
                )

    return pd.DataFrame(all_metrics), pd.DataFrame(all_predictions)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run project-level RQ3 tabular survival models.")
    parser.add_argument("--features", type=Path, default=DEFAULT_FEATURES)
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR)
    parser.add_argument(
        "--models",
        default="dummy,logreg,rf,extratrees,histgb,xgboost,deep_resmlp,deep_attentive_mlp,deep_fttransformer",
    )
    parser.add_argument("--protocols", default="stratified,company_grouped")
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--deep-epochs", type=int, default=80)
    parser.add_argument("--deep-batch-size", type=int, default=128)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    features = pd.read_csv(args.features)
    metrics, predictions = run_project_level_models(
        features,
        models=parse_list(args.models),
        protocols=parse_list(args.protocols),
        n_splits=args.n_splits,
        random_state=args.random_state,
        deep_epochs=args.deep_epochs,
        deep_batch_size=args.deep_batch_size,
    )
    args.outdir.mkdir(parents=True, exist_ok=True)
    metrics_path = args.outdir / "rq3_project_level_model_performance.csv"
    pred_path = args.outdir / "rq3_project_level_oof_predictions.csv"
    metrics.to_csv(metrics_path, index=False)
    predictions.to_csv(pred_path, index=False)
    print(f"wrote metrics: {metrics_path} rows={len(metrics)}")
    print(f"wrote predictions: {pred_path} rows={len(predictions)}")
    if not metrics.empty:
        print(metrics.sort_values(["protocol", "roc_auc"], ascending=[True, False]).to_string(index=False))
    skipped = [name for name in parse_list(args.models) if name in DEEP_MODELS and torch is None]
    skipped.extend(name for name in parse_list(args.models) if name in XGBOOST_MODELS and XGBClassifier is None)
    if skipped:
        print("skipped unavailable optional models:", ",".join(skipped))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
