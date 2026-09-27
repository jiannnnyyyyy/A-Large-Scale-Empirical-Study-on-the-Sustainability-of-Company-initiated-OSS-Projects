#!/usr/bin/env python3
"""Replay the recorded company bootstrap without collection or model fitting."""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss

ROOT = Path(__file__).resolve().parents[1]
METRICS = ['roc_auc', 'pr_auc', 'brier']

def values(y, p):
    two = len(np.unique(y)) == 2
    return np.array([roc_auc_score(y,p) if two else np.nan,
        average_precision_score(y,p) if two else np.nan, brier_score_loss(y,p)])

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reps',type=int,default=2000)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--check',action='store_true',help='Compare all 36 results to the stored intervals (requires seed=42, reps=2000).')
    parser.add_argument('--output',type=Path,help='Optional new output CSV; refuses to overwrite existing files.')
    args=parser.parse_args()
    if args.reps<2: parser.error('--reps must be >=2')
    if args.check and (args.reps!=2000 or args.seed!=42): parser.error('--check requires seed=42 and reps=2000')
    result_dir=ROOT/'results/rq3_temporal_landmark'
    oof=pd.read_csv(result_dir/'oof_predictions.csv').rename(columns={'y_true_corrected':'y_true','p_active_corrected':'p_active'})
    loo=pd.read_csv(result_dir/'leave_one_company_out_predictions.csv')
    best=pd.read_csv(result_dir/'best_models.csv').query("protocol == 'company_grouped'")
    rng=np.random.default_rng(args.seed); rows=[]
    for _,choice in best.iterrows():
        w,m=int(choice.window_months),choice.model
        for source,table in [('five_fold_grouped_oof',oof[oof.protocol=='company_grouped']),('leave_one_company_out',loo)]:
            g=table[(table.window_months==w)&(table.model==m)]
            companies=sorted(g.company_name.unique())
            pieces=[(g.loc[g.company_name==c,'y_true'].to_numpy(int),g.loc[g.company_name==c,'p_active'].to_numpy(float)) for c in companies]
            company_values=np.vstack([values(y,p) for y,p in pieces])
            pooled=[]; macro=[]
            for _ in range(args.reps):
                # Same ordering/sequence as the original generator's company-ID sampling.
                indexes=rng.choice(len(companies),size=len(companies),replace=True)
                y=np.concatenate([pieces[i][0] for i in indexes]);p=np.concatenate([pieces[i][1] for i in indexes])
                pooled.append(values(y,p))
                selected=company_values[indexes]
                macro.append([np.mean(selected[np.isfinite(selected[:,j]),j]) if np.isfinite(selected[:,j]).any() else np.nan for j in range(3)])
            pooled_point=values(g.y_true.to_numpy(int),g.p_active.to_numpy(float))
            macro_point=np.nanmean(company_values,axis=0)
            for aggregation,draws,point in [('pooled',pooled,pooled_point),('macro_company',macro,macro_point)]:
                draws=np.asarray(draws)
                for j,metric in enumerate(METRICS):
                    clean=draws[np.isfinite(draws[:,j]),j]
                    low,high=np.quantile(clean,[.025,.975]) if len(clean)>1 else (np.nan,np.nan)
                    rows.append(dict(source=source,window_months=w,model=m,aggregation=aggregation,metric=metric,estimate=point[j],ci95_low=low,ci95_high=high,bootstrap_reps=args.reps,bootstrap_unit='company'))
    out=pd.DataFrame(rows)
    if args.check:
        keys=['source','window_months','model','aggregation','metric']
        stored=pd.read_csv(result_dir/'uncertainty_intervals.csv').set_index(keys)
        replay=out.set_index(keys).reindex(stored.index)
        columns=['estimate','ci95_low','ci95_high']
        delta=np.abs(replay[columns].to_numpy()-stored[columns].to_numpy())
        if not np.allclose(replay[columns],stored[columns],rtol=1e-8,atol=1e-10,equal_nan=True):
            raise ValueError('Bootstrap replay differs; max absolute error: '+str(np.nanmax(delta)))
        print(json.dumps({'status':'passed','rows':len(out),'replicates_per_source_window':args.reps,'seed':args.seed,'maximum_absolute_difference':float(np.nanmax(delta))},indent=2))
    else:
        print(out.to_string(index=False))
    if args.output:
        with args.output.open('x') as handle: out.to_csv(handle,index=False)

if __name__=='__main__': main()
