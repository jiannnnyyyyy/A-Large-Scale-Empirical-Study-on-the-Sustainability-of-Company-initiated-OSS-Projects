#!/usr/bin/env python3
"""Offline integrity and numerical checks; no data collection or model training."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr
from sklearn.metrics import (roc_auc_score, average_precision_score, brier_score_loss,
    accuracy_score, balanced_accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix)

ROOT = Path(__file__).resolve().parents[1]
COUNTS = {}

def require(condition, message):
    if not condition:
        raise ValueError(message)

def table(rel):
    return pd.read_csv(ROOT / rel)

def near(actual, expected, message, rtol=1e-6, atol=1e-9):
    require(np.isclose(actual, expected, rtol=rtol, atol=atol, equal_nan=True),
            f"{message}: recomputed={actual}, stored={expected}")

def metrics(frame, single_class_na=False):
    y=frame.y_true.to_numpy(int); p=frame.p_active.to_numpy(float)
    require(len(y)>0 and np.isfinite(p).all() and ((p>=0)&(p<=1)).all(), 'Invalid predictions')
    hard=(p>=0.5).astype(int)
    two=len(np.unique(y))==2
    tn,fp,fn,tp=confusion_matrix(y,hard,labels=[0,1]).ravel()
    out=dict(n=len(y),positive=y.sum(),negative=(1-y).sum(),positive_corrected=y.sum(),
        roc_auc=roc_auc_score(y,p) if two else np.nan,
        pr_auc=average_precision_score(y,p) if two or not single_class_na else np.nan,
        brier=brier_score_loss(y,p),accuracy=accuracy_score(y,hard),
        precision=precision_score(y,hard,zero_division=0),recall=recall_score(y,hard,zero_division=0),
        f1=f1_score(y,hard,zero_division=0),tn=tn,fp=fp,fn=fn,tp=tp)
    if two: out['balanced_accuracy']=balanced_accuracy_score(y,hard)
    return out

def compare(row, values, label):
    for key,value in values.items():
        if key in row.index: near(value,row[key],label+'/'+key)

def main():
    hashes={}
    for line in (ROOT/'metadata/file_hashes.sha256').read_text().splitlines():
        digest,rel=line.split(None,1)
        require(rel not in hashes, 'Duplicate hash entry')
        p=ROOT/rel
        require(p.is_file() and p.resolve().is_relative_to(ROOT.resolve()),'Missing/unsafe file: '+rel)
        require(hashlib.sha256(p.read_bytes()).hexdigest()==digest,'Hash mismatch: '+rel)
        hashes[rel]=digest
    actual={p.relative_to(ROOT).as_posix() for p in ROOT.rglob('*') if p.is_file()
            and p.relative_to(ROOT).as_posix()!='metadata/file_hashes.sha256'
            and '__pycache__' not in p.parts}
    require(set(hashes)==actual,'Checksum coverage mismatch: '+str(actual.symmetric_difference(hashes)))
    manifest=json.loads((ROOT/'metadata/manifest.json').read_text())
    require(manifest['source_file_count']==len(hashes),'Manifest file count mismatch')
    COUNTS['hashes_checked']=len(hashes)

    features=table('data/rq3_temporal_landmark/features.csv')
    labels=table('data/rq3_temporal_landmark/final_label_table.csv')
    mapping=table('data/rq3_temporal_landmark/label_mapping_audit.csv')
    require(labels.label_corrected_78.value_counts().to_dict()=={'inactive':610,'active':402},'Corrected labels')
    require(len(mapping)==1012 and mapping.repo_full_name.is_unique and mapping.label_source_name.is_unique,'Label join')
    lookup=dict(zip(labels.name.str.lower(),labels.label_corrected_78.map({'active':1,'inactive':0})))
    require((mapping.label_source_name.str.lower().map(lookup)==mapping.label_corrected).all(),'Label mapping values')
    targets=mapping.set_index('repo_full_name').label_corrected
    require(len(features)==3036 and set(features.window_months)=={12,24,36},'Window cohort')
    require(not features.duplicated(['repo_full_name','window_months']).any(),'Duplicate feature rows')
    require((features.repo_full_name.map(targets)==features.label_corrected).all(),'Feature labels')
    for _,g in features.groupby('window_months'): require(set(g.repo_full_name)==set(targets.index),'Window identities')
    audit=table('data/rq3_temporal_landmark/window_audit.csv')
    require(len(audit)==3036,'Window audit count')
    creation=pd.PeriodIndex(audit.creation_ym,freq='M');landmark=pd.PeriodIndex(audit.landmark_ym,freq='M')
    latest=pd.PeriodIndex(audit.retention_latest_information_month,freq='M')
    require(np.array_equal(landmark.asi8-creation.asi8+1,audit.window_months.to_numpy()),'Window bounds')
    require((latest<=landmark).all() and (landmark<pd.Period('2025-01',freq='M')).all(),'Monthly temporal bounds')
    require((audit.months_with_csv_rows+audit.missing_months_zero_filled==audit.window_months).all(),'Monthly audit arithmetic')
    fc=json.loads((ROOT/'data/rq3_temporal_landmark/feature_columns.json').read_text())
    require(len(fc)==47 and set(fc)==set(features)-{'repo_full_name','company_name','window_months','landmark_ym','label_corrected'},'Feature list')

    pred=table('results/rq3_temporal_landmark/oof_predictions.csv').rename(columns={'y_true_corrected':'y_true','p_active_corrected':'p_active'})
    require(len(pred)==54648 and not pred.duplicated(['repo_full_name','window_months','protocol','model']).any(),'OOF coverage')
    require((pred.repo_full_name.map(targets)==pred.y_true).all(),'OOF targets')
    perf=table('results/rq3_temporal_landmark/model_performance.csv').set_index(['window_months','protocol','model'])
    folds=table('results/rq3_temporal_landmark/fold_metrics.csv').set_index(['window_months','protocol','model','fold'])
    composition=table('results/rq3_temporal_landmark/fold_composition.csv')
    for key,g in pred.groupby(['window_months','protocol','model']):
        require(set(g.repo_full_name)==set(targets.index),'Missing OOF identities')
        compare(perf.loc[key],metrics(g),'OOF '+str(key))
        if key[1]=='company_grouped': require((g.groupby('company_name').fold.nunique()==1).all(),'Company split across folds')
        for fold,part in g.groupby('fold'): compare(folds.loc[(*key,fold)],metrics(part),'Fold '+str((*key,fold)))
    require((pred.groupby(['protocol','repo_full_name']).fold.nunique()==1).all(),'Fold differs by model/window')
    for _,row in composition.iterrows():
        g=pred[(pred.window_months==row.window_months)&(pred.protocol==row.protocol)&(pred.model=='dummy')&(pred.fold==row.fold)]
        require(len(g)==row.test_n and g.y_true.sum()==row.test_positive and row.train_n+row.test_n==1012,'Fold sizes')
        require(set(g.company_name)==set(row.test_companies.split(';')),'Company composition')
    COUNTS['pooled_model_metrics_checked']=len(perf);COUNTS['fold_metrics_checked']=len(folds)

    loo=table('results/rq3_temporal_landmark/leave_one_company_out_predictions.csv')
    best=table('results/rq3_temporal_landmark/best_models.csv').query("protocol=='company_grouped'")
    company=table('results/rq3_temporal_landmark/company_level_performance.csv')
    intervals=table('results/rq3_temporal_landmark/uncertainty_intervals.csv')
    loo_fold=table('results/rq3_temporal_landmark/leave_one_company_out_fold_metrics.csv')
    require(len(loo)==3036 and not loo.duplicated(['repo_full_name','window_months']).any(),'LOO identities')
    require((loo.repo_full_name.map(targets)==loo.y_true).all(),'LOO labels')
    for _,chosen in best.sort_values('window_months').iterrows():
        w=chosen.window_months;m=chosen.model
        for source,frame in [('five_fold_grouped_oof',pred[pred.protocol=='company_grouped']),('leave_one_company_out',loo)]:
            g=frame[(frame.window_months==w)&(frame.model==m)]
            require(len(g)==1012 and g.company_name.nunique()==12,'Company protocol sample')
            vals=[]
            for name,part in g.groupby('company_name'):
                value=metrics(part,single_class_na=True);vals.append(value)
                row=company[(company.source==source)&(company.window_months==w)&(company.company_name==name)].iloc[0]
                compare(row,value,'Company '+str((source,w,name)))
                if source=='leave_one_company_out':
                    require(part.fold.nunique()==1,'LOO company fold')
                    compare(loo_fold[(loo_fold.window_months==w)&(loo_fold.held_out_company==name)].iloc[0],value,'LOO fold')
            pooled=metrics(g,single_class_na=True)
            for _,row in intervals[(intervals.source==source)&(intervals.window_months==w)].iterrows():
                point=pooled[row.metric] if row.aggregation=='pooled' else np.nanmean([v[row.metric] for v in vals])
                near(point,row.estimate,'Interval point');require(0<=row.ci95_low<=row.ci95_high<=1,'Interval bounds')
                require(row.bootstrap_reps==2000 and row.bootstrap_unit=='company','Bootstrap metadata')
    COUNTS['company_metrics_checked']=len(company);COUNTS['interval_point_estimates_checked']=len(intervals)

    candidate=table('data/sampling/main_repo_candidates_audit.csv');selection=table('data/sampling/main_repo_selection.csv')
    auto=table('data/sampling/main_repo_selected_for_analysis.csv');manual=table('data/sampling/main_repo_manual_review.csv')
    final=table('data/sampling/final_main_repo.csv');changes=table('data/sampling/repository_replacement_audit.csv')
    additions=table('data/sampling/foundation_community_additions.csv')
    require(len(candidate)==1769 and candidate.project_group.nunique()==1089,'Candidate grouping')
    require((candidate.groupby('project_group').size()==1).sum()==1021,'Single-candidate groups')
    require(len(selection)==1089 and len(auto)==980 and len(manual)==108,'Selection branches')
    require(not(set(auto.name)&set(manual.name)),'Overlapping branches')
    require(set(selection.name)-set(auto.name)-set(manual.name)=={'azure/azure-batch-apps-blender'},'Unselected group')
    require(len(changes)==23 and set(final.name)==set(auto.name)|set(changes.new_name),'Final 1003 derivation')
    require(len(final)==1003 and len(additions)==9,'Foundation additions')

    h3=table('data/h3/dominance_share_analysis_sample.csv');h3r=table('data/h3/dominance_share_mann_whitney.csv').iloc[0]
    x=h3.loc[h3.survived_2025==1,'dominance_share'];y=h3.loc[h3.survived_2025==0,'dominance_share']
    u,p=mannwhitneyu(x,y,alternative='two-sided');near(u,h3r.u_statistic,'H3 U');near(p,h3r.p_value,'H3 p',atol=0)
    near(2*u/(len(x)*len(y))-1,h3r.rank_biserial_effect,'H3 effect')
    h4=table('data/h4/annualized_lifetime/h4_lifetime_annualized_features.csv')
    sp=table('results/h4/annualized_lifetime/h4_lifetime_annualized_spearman_label.csv');mw=table('results/h4/annualized_lifetime/h4_lifetime_annualized_mann_whitney.csv')
    # Rebuild exact rates from integer counts/durations to preserve the original
    # floating-point tie pattern instead of ranking CSV-rounded ratios.
    h4["lifetime_collaborating_companies_per_year"]=h4.collaboration_company_total/(h4.lifespan_months/12)
    h4["lifetime_enterprise_only_per_year"]=h4.lifetime_enterprise_only_total/(h4.lifespan_months/12)
    for variable in ['collaboration_company_total','lifetime_enterprise_only_per_year','lifetime_collaborating_companies_per_year']:
        rr=sp[sp.variable==variable].iloc[0];rho,p=spearmanr(h4[variable],h4.label_corrected)
        near(rho,rr.rho,'H4 rho '+variable,atol=1e-10);near(p,rr.p_value,'H4 p '+variable,rtol=1e-7,atol=0)
        rr=mw[mw.variable==variable].iloc[0];x=h4.loc[h4.label_corrected==1,variable];y=h4.loc[h4.label_corrected==0,variable]
        near(x.median(),rr.active_median,'H4 active median');near(y.median(),rr.inactive_median,'H4 inactive median')
        near(mannwhitneyu(x,y,alternative='two-sided').pvalue,rr.p_value,'H4 MW p',rtol=1e-7,atol=0)
    importance=table('results/rq3_shap/rq3_histgb_shap_importance.csv');shap=table('results/rq3_shap/rq3_histgb_shap_values.csv')
    require(len(shap)==1012 and int(shap.survived_2025.sum())==334,'SHAP snapshot')
    for _,row in importance.iterrows(): near(shap['shap__'+row.feature].abs().mean(),row.mean_abs_shap,'SHAP importance')
    for filename in ['activity_threshold_sensitivity.csv','maintenance_signal_sensitivity.csv','transfer_successor_sensitivity.csv']:
        d=table('results/outcome_sensitivity/'+filename)
        require((d.active_projects+d.inactive_projects==1012).all(),'Sensitivity denominator')
        require(np.allclose(d.active_projects/1012,d.active_rate),'Sensitivity rate')
    succ=table('results/outcome_sensitivity/successor_project_comparison.csv')
    require(len(succ)==13 and (succ.label_corrected_78=='active').sum()==9,'Successor policies')
    COUNTS['sensitivity_check_scope']='aggregate arithmetic only; raw event histories unavailable'
    COUNTS['status']='passed';COUNTS['windows']=[12,24,36];COUNTS['corrected_label_counts']={'active':402,'inactive':610}
    print(json.dumps(COUNTS,indent=2))

if __name__=='__main__': main()
