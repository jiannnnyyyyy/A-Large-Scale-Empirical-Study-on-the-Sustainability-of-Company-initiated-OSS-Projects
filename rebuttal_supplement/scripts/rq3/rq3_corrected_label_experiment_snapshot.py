#!/usr/bin/env python3
"""Early-window classification with corrected labels and project-level motivation.

The endpoint is the user-supplied corrected label, which includes retrospective
successor/multisignal evidence. It is NOT a pure 2025-commit outcome. Homepage
links reproduce the existing artifact's identity mapping, not a claim that a
fork, component, sample repository and its homepage are identical repositories.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import shutil
import sys
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from rq3_early_landmark_feature_builder import aggregate_window, parse_period, DEFAULT_PROJECT_TABLE

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / '1'))
import rq3_project_level_modeling as models

LABELS = ROOT / 'early_landmark_results/final_label_table.csv'
MOTIVATION = ROOT.parent / 'H3/h3_motivation_coding_3class_llm_reviewed.csv'
IDENTITIES = Path('<SUPPLEMENT_ROOT>/data/final_project_table.csv')
MODEL_NAMES = ('dummy', 'logreg', 'rf', 'extratrees', 'histgb', 'xgboost',
               'deep_resmlp', 'deep_attentive_mlp', 'deep_fttransformer')
IDS = ['repo_full_name', 'company_name', 'window_months', 'landmark_ym', 'label_corrected']


def normalized(value):
    return str(value).strip().casefold()


def github_repo(url):
    parsed = urlparse(str(url))
    parts = parsed.path.strip('/').split('/')
    if parsed.hostname not in {'github.com', 'www.github.com'} or len(parts) < 2:
        return ''
    return normalized('/'.join(parts[:2]))


def align_labels(projects, labels, identities):
    """Name-first, then recorded homepage; fail on ambiguous or missing matches."""
    projects = projects.copy()
    projects['_key'] = projects.repo_full_name.map(normalized)
    labels = labels.copy()
    labels['_key'] = labels.name.map(normalized)
    identities = identities.copy()
    identities['_key'] = identities.name.map(normalized)
    for name, frame in [('projects', projects), ('labels', labels), ('identities', identities)]:
        if frame['_key'].duplicated().any():
            raise ValueError(f'duplicate normalized keys in {name}')
    label_values = labels.label_corrected_78.map(normalized).map({'active': 1, 'inactive': 0})
    if label_values.isna().any():
        raise ValueError('unknown corrected label')
    labels['_target'] = label_values.astype(int)
    source_names = dict(zip(projects['_key'], projects.repo_full_name))
    homepages = identities.set_index('_key').homepage.to_dict()
    audit = []
    for _, row in labels.iterrows():
        key = row['_key']
        homepage = homepages.get(key, '')
        if key in source_names:
            match, method = key, 'normalized_name'
        else:
            match, method = github_repo(homepage), 'artifact_homepage'
        if match not in source_names:
            raise ValueError(f'unmatched label: {row["name"]}; homepage={homepage}')
        audit.append(dict(repo_full_name=source_names[match], label_source_name=row['name'],
                          full_name_now=row['full_name_now'], mapping_method=method,
                          mapping_homepage=homepage if method == 'artifact_homepage' else '',
                          label_corrected=int(row['_target']),
                          label_original_in_new_table=row['label_original']))
    audit = pd.DataFrame(audit)
    if audit.repo_full_name.duplicated().any() or set(audit.repo_full_name) != set(projects.repo_full_name):
        raise ValueError('label mapping is not a complete one-to-one match')
    merged = projects.merge(audit, on='repo_full_name', validate='one_to_one')
    audit = audit.merge(projects[['repo_full_name', 'survived_2025']], on='repo_full_name', validate='one_to_one')
    audit = audit.rename(columns={'survived_2025': 'previous_model_label'})
    audit['changed_vs_previous_model'] = audit.label_corrected.ne(audit.previous_model_label)
    return merged.drop(columns='_key'), audit


def make_features(projects, motivation, windows=(12, 24, 36)):
    motivation = motivation.copy()
    motivation['_key'] = motivation.repo_full_name.map(normalized)
    if motivation['_key'].duplicated().any():
        raise ValueError('duplicate motivation keys')
    lookup = motivation.set_index('_key')
    rows, audits = [], []
    for _, project in projects.iterrows():
        repo = project.repo_full_name
        motive = lookup.loc[normalized(repo)]
        if pd.isna(motive.motivation_category) or pd.isna(motive.motivation_subcategory_code):
            raise ValueError(f'missing motivation: {repo}')
        creation = parse_period(project.creation_ym)
        if creation is None:
            raise ValueError(f'invalid creation month: {repo}')
        path = Path(project.metrics_path)
        monthly = pd.read_csv(path)
        periods = monthly.year_month.map(parse_period)
        if periods.isna().any() or periods.duplicated().any():
            raise ValueError(f'invalid or duplicate monthly dates: {repo}')
        for window in windows:
            landmark = creation + window - 1
            # Historical labels/death dates must not select the corrected cohort.
            if landmark >= pd.Period('2025-01', freq='M'):
                raise ValueError(f'landmark overlaps nominal outcome year: {repo}, {window}')
            stats = aggregate_window(monthly, creation, window)
            stats = {key.split('__', 1)[1]: val for key, val in stats.items()}
            row = dict(repo_full_name=repo, company_name=project.company_name,
                       window_months=window, landmark_ym=str(landmark),
                       label_corrected=int(project.label_corrected),
                       static__is_match=project.is_match, static__creation_year=creation.year,
                       static__category=project.category, static__mainLanguage=project.mainLanguage,
                       motivation_category=motive.motivation_category,
                       motivation_subcategory=motive.motivation_subcategory_code)
            row.update(stats)
            rows.append(row)
            audits.append(dict(repo_full_name=repo, window_months=window,
                               creation_ym=str(creation), landmark_ym=str(landmark),
                               retention_last_base_month=str(landmark-3),
                               retention_latest_information_month=str(landmark),
                               months_with_csv_rows=int(((periods >= creation) & (periods <= landmark)).sum()),
                               missing_months_zero_filled=window-int(((periods >= creation) & (periods <= landmark)).sum()),
                               old_observed_months=project.observed_months,
                               excluded_by_old_cohort_rule=bool(project.observed_months < window),
                               label_corrected=int(project.label_corrected), metrics_path=str(path)))
    return pd.DataFrame(rows), pd.DataFrame(audits)


def deep_prediction(name, train, test, columns, seed):
    """Same architectures and optimizer; fit preprocessing on inner train only."""
    torch = models.torch
    cfg = models.DeepConfig()
    models.set_torch_seed(seed)
    y = train.label_corrected.to_numpy(dtype=int)
    fit_idx, val_idx = models.train_validation_indices(y, seed, cfg.val_fraction)
    prep = models.build_preprocessor(train, columns, scale_numeric=True)
    prep.fit(train.iloc[fit_idx][columns])
    x = prep.transform(train[columns]).astype('float32')
    xtest = prep.transform(test[columns]).astype('float32')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = models.make_deep_model(name, x.shape[1]).to(device)
    pos = max(float(y[fit_idx].sum()), 1.)
    neg = max(float(len(fit_idx)-y[fit_idx].sum()), 1.)
    loss_fn = models.nn.BCEWithLogitsLoss(pos_weight=torch.tensor([neg/pos], device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    x = torch.tensor(x, device=device)
    yt = torch.tensor(y.astype('float32'), device=device)
    best, loss_best, stale, best_epoch = None, float('inf'), 0, 0
    for epoch in range(cfg.epochs):
        model.train()
        order = np.random.permutation(fit_idx)
        for start in range(0, len(order), cfg.batch_size):
            idx = order[start:start+cfg.batch_size]
            optimizer.zero_grad(set_to_none=True)
            loss_fn(model(x[idx]), yt[idx]).backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            loss = loss_fn(model(x[val_idx]), yt[val_idx]).item()
        if loss < loss_best-1e-5:
            best, loss_best, stale, best_epoch = copy.deepcopy(model.state_dict()), loss, 0, epoch+1
        else:
            stale += 1
        if stale >= cfg.patience:
            break
    if best is None:
        raise RuntimeError('no finite neural validation loss')
    model.load_state_dict(best)
    model.eval()
    with torch.no_grad():
        pred = torch.sigmoid(model(torch.tensor(xtest, device=device))).cpu().numpy()
    return pred.astype(float), dict(epochs_run=epoch+1, best_epoch=best_epoch,
                                   inner_train_n=len(fit_idx), inner_validation_n=len(val_idx))


def run(features, out):
    columns = [c for c in features if c not in IDS]
    (out/'feature_columns.json').write_text(json.dumps(columns, indent=2)+'\n')
    metrics, predictions, fold_metrics, splits, neural_training = [], [], [], [], []
    for window, frame in features.groupby('window_months', sort=True):
        frame = frame.reset_index(drop=True)
        y = frame.label_corrected.to_numpy(dtype=int)
        split_frame = frame.assign(survived_2025=y)
        registry = models.model_registry(42, frame, columns)
        if 'xgboost' not in registry or models.torch is None:
            raise RuntimeError('all eight requested models must be available')
        for protocol in ('stratified', 'company_grouped'):
            folds = list(models.split_iterator(split_frame, protocol, 5, 42))
            fold_ids = np.full(len(frame), -1, dtype=int)
            for fold, (train_idx, test_idx) in enumerate(folds, 1):
                if set(train_idx) & set(test_idx):
                    raise AssertionError('project leakage')
                if protocol == 'company_grouped':
                    assert not set(frame.iloc[train_idx].company_name) & set(frame.iloc[test_idx].company_name)
                fold_ids[test_idx] = fold
                splits.append(dict(window_months=int(window), protocol=protocol, fold=fold,
                                   train_n=len(train_idx), test_n=len(test_idx),
                                   test_positive=int(y[test_idx].sum()),
                                   test_companies=';'.join(sorted(set(frame.iloc[test_idx].company_name)))))
            assert (fold_ids > 0).all()
            for name in MODEL_NAMES:
                pred = np.full(len(frame), np.nan)
                for fold, (train_idx, test_idx) in enumerate(folds, 1):
                    if name in models.DEEP_MODELS:
                        values, details = deep_prediction(name, frame.iloc[train_idx], frame.iloc[test_idx], columns, 42+fold)
                        neural_training.append(dict(window_months=int(window), protocol=protocol,
                                                    model=name, fold=fold, **details))
                    else:
                        values = models.fit_predict_model(registry[name], frame.iloc[train_idx][columns],
                                                          y[train_idx], frame.iloc[test_idx][columns])
                    pred[test_idx] = values
                    record = models.metrics_row(y[test_idx], values, protocol, name)
                    record['positive_corrected'] = record.pop('positive_survived')
                    fold_metrics.append(dict(window_months=int(window), fold=fold, **record))
                assert np.isfinite(pred).all() and ((pred >= 0) & (pred <= 1)).all()
                record = models.metrics_row(y, pred, protocol, name)
                record['positive_corrected'] = record.pop('positive_survived')
                metrics.append(dict(window_months=int(window), **record))
                predictions.append(frame[['repo_full_name', 'company_name']].assign(
                    window_months=int(window), protocol=protocol, model=name, fold=fold_ids,
                    y_true_corrected=y, p_active_corrected=pred))
                pd.DataFrame(metrics).to_csv(out/'rq3_early_landmark_model_performance.csv', index=False)
                pd.concat(predictions, ignore_index=True).to_csv(out/'rq3_early_landmark_oof_predictions.csv', index=False)
                pd.DataFrame(fold_metrics).to_csv(out/'fold_metrics.csv', index=False)
                pd.DataFrame(splits).to_csv(out/'fold_composition.csv', index=False)
                pd.DataFrame(neural_training).to_csv(out/'neural_training.csv', index=False)
                print(f'{window}m {protocol:15} {name:19} AUC={record["roc_auc"]:.4f} AP={record["pr_auc"]:.4f}', flush=True)
    result = pd.DataFrame(metrics)
    real = result[result.model.ne('dummy')]
    best = real.loc[real.groupby(['window_months', 'protocol']).roc_auc.idxmax()]
    best.to_csv(out/'best_models.csv', index=False)
    return result


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--outdir', type=Path, default=ROOT/'early_landmark_results/revised_labels_motivation')
    parser.add_argument('--build-only', action='store_true')
    args = parser.parse_args()
    out = args.outdir
    out.mkdir(parents=True, exist_ok=True)
    projects, mapping = align_labels(pd.read_csv(DEFAULT_PROJECT_TABLE), pd.read_csv(LABELS), pd.read_csv(IDENTITIES))
    mapping.to_csv(out/'label_mapping_audit.csv', index=False)
    features, audit = make_features(projects, pd.read_csv(MOTIVATION))
    features.to_csv(out/'features.csv', index=False)
    audit.to_csv(out/'window_audit.csv', index=False)
    cohort = features.groupby('window_months').label_corrected.agg(['count', 'sum'])
    cohort.columns = ['n', 'positive_corrected']
    cohort['negative_corrected'] = cohort.n-cohort.positive_corrected
    cohort['positive_fraction'] = cohort.positive_corrected/cohort.n
    cohort.to_csv(out/'cohort_counts.csv')
    snapshot = out/'inputs'
    snapshot.mkdir(exist_ok=True)
    inputs = dict(labels=LABELS, projects=DEFAULT_PROJECT_TABLE, motivation=MOTIVATION, identities=IDENTITIES,
                  runner=Path(__file__), aggregator=ROOT/'rq3_early_landmark_feature_builder.py',
                  models=ROOT/'1/rq3_project_level_modeling.py')
    for path in inputs.values():
        shutil.copy2(path, snapshot/path.name)
    import sklearn, torch, xgboost
    manifest = dict(status='features_ready', source_column='label_corrected_78',
                    endpoint='user-corrected status, includes 2026 evidence; not pure 2025 commit activity',
                    cohort='calendar-complete windows before 2025, no old death-based exclusions',
                    motivation='time-invariant project-level category and subcategory as requested',
                    retention='only base months 1..L-3, whose forward outcomes finish by L',
                    static_metadata='retained from previous experiment; not independently historically timestamped',
                    missing_months='zero-filled under complete commit-extraction assumption',
                    identity='name-first then artifact homepage; component/fork/sample mappings retained for comparability',
                    versions=dict(pandas=pd.__version__, numpy=np.__version__, sklearn=sklearn.__version__,
                                  torch=torch.__version__, xgboost=xgboost.__version__),
                    inputs={k:dict(path=str(v), sha256=sha(v)) for k,v in inputs.items()},
                    random_seed=42, folds=5, models=list(MODEL_NAMES),
                    inner_validation='stratified 20%; preprocessing/class weights fitted on inner training only',
                    probabilities='uncalibrated, threshold=0.5; pr_auc column stores average precision')
    (out/'manifest.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False)+'\n')
    print(cohort.to_string(), flush=True)
    if args.build_only:
        return
    models.torch.set_num_threads(2)
    with threadpool_limits(limits=4):
        run(features, out)
    manifest['status'] = 'complete'
    (out/'manifest.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False)+'\n')


if __name__ == '__main__':
    main()
