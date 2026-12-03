"""Refit fold-local topology adjustments, then regenerate the manuscript contrasts."""
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from _context import RIDGE, RUN, SEED, SETTINGS, input_path, load_cohort, write_json
from _context import (
    paired_bootstrap,
    outer_folds,
    label_map, load_cells, patient_sort_key,
    DAPI_FEATURES, FEATURES, K17_FEATURES, PATIENT_SUMMARIES, TOPOLOGY_FEATURES,
    metrics,
    summarize_fold,
    fit_cell_model, score_cells,
    fit_patient_model,
    patient_table_from_scores,
)
from _early_topology import report as early_topology
from _stats import bootstrap_scores

OUT = RUN/'topology_301_75'
NON_TOPOLOGY = [f for f in FEATURES if f not in TOPOLOGY_FEATURES]
RESIDUAL_INPUTS = NON_TOPOLOGY + TOPOLOGY_FEATURES


def nuisance_matrix(cells):
    return np.column_stack([cells.k17_intensity_mean, np.log1p(cells.k17_geometry_obj_px.clip(lower=0))])


def adjusted_scores(train, valid, labels, seed):
    train_x,valid_x = [nuisance_matrix(c) for c in (train,valid)]
    median = np.nanmedian(train_x,axis=0)
    train_x,valid_x = [np.column_stack([np.ones(len(x)),np.where(np.isfinite(x),x,median)])
                       for x in (train_x,valid_x)]
    y,y_valid = [c[TOPOLOGY_FEATURES].to_numpy() for c in (train,valid)]
    filling = np.nanmedian(y,axis=0)
    filling = np.where(np.isfinite(filling),filling,0.)
    y,y_valid = [np.where(np.isfinite(x),x,filling) for x in (y,y_valid)]
    # Each residualizer sees only the cells in this training partition.
    beta = np.column_stack([np.linalg.lstsq(train_x,feature,rcond=None)[0] for feature in y.T])
    train_resid,valid_resid = train.copy(),valid.copy()
    train_resid[TOPOLOGY_FEATURES] = y-train_x@beta
    valid_resid[TOPOLOGY_FEATURES] = y_valid-valid_x@beta
    model = fit_cell_model(train_resid,labels,RESIDUAL_INPUTS,seed)
    return score_cells(model,valid_resid,RESIDUAL_INPUTS)


def adjusted_summaries(train, valid, labels, train_ids, valid_ids, seed):
    pids = np.asarray(sorted(train_ids,key=patient_sort_key))
    classes = np.asarray([labels[p] for p in pids])
    scores = np.full(len(train),np.nan)
    cv = StratifiedKFold(SETTINGS['n_inner_folds'],shuffle=True,random_state=seed)
    for it,iv in cv.split(np.zeros(len(pids)),classes):
        subset = train[train.pid.isin(pids[it])]
        mask = train.pid.isin(pids[iv])
        scores[mask] = adjusted_scores(subset,train[mask],labels,seed)
    if not np.isfinite(scores).all():
        raise ValueError('Incomplete residualized cross-fit')
    negative = train.label.eq(0)
    threshold = np.percentile(scores[negative],SETTINGS['cell_threshold_percentile'])
    heldout_scores = adjusted_scores(train,valid,labels,SEED)
    return (patient_table_from_scores(train,scores,threshold,train_ids),
            patient_table_from_scores(valid,heldout_scores,threshold,valid_ids))


def refit(cells, patients):
    labels = label_map(cells)
    ids = np.asarray(sorted(patients.index,key=patient_sort_key))
    fold_count = SETTINGS['n_outer_folds']
    pieces = []
    for i,(tr, va) in enumerate(outer_folds(ids,[labels[p] for p in ids],SEED,fold_count,5)):
        train_ids,valid_ids = ids[tr],ids[va]
        train,valid = cells[cells.pid.isin(train_ids)],cells[cells.pid.isin(valid_ids)]
        row = {'pid':valid_ids,'label':[labels[p] for p in valid_ids],'repeat':i//fold_count,'fold':i%fold_count}
        seed = SEED+9000+i
        for key,panel in [('P_nonT',NON_TOPOLOGY),('P_T',TOPOLOGY_FEATURES),('P_full_raw',FEATURES)]:
            a,b,*_ = summarize_fold(train,valid,labels,train_ids,valid_ids,panel,seed)
            row[key] = fit_patient_model(a,labels,seed=SEED).predict_proba(b[PATIENT_SUMMARIES])[:,1]
        a,b = adjusted_summaries(train,valid,labels,train_ids,valid_ids,seed)
        row['P_full_resid'] = fit_patient_model(a,labels,seed=SEED).predict_proba(b[PATIENT_SUMMARIES])[:,1]
        pieces.append(pd.DataFrame(row))
        if (i+1)%5==0:
            print(f'Topology {len(ids)} patients: {i+1}/25 folds',flush=True)
    return pd.concat(pieces,ignore_index=True)


def report(predictions, suffix, comparisons):
    columns = ['P_nonT','P_T','P_full_raw','P_full_resid']
    by_repeat = []
    for key,frame in predictions.groupby('repeat'):
        for model in columns:
            by_repeat.append({'model':model,'repeat':key,**metrics(frame.label,frame[model])})
    pd.DataFrame(by_repeat).drop(columns=['LogLoss', 'mean_predicted', 'observed_rate']).to_csv(OUT/f'repeat_{suffix}.csv',index=False)
    consensus = predictions.groupby(['pid','label'],as_index=False)[columns].mean()
    values = pd.DataFrame([{'model':model,**metrics(consensus.label,consensus[model])} for model in columns])
    values.drop(columns=['LogLoss', 'mean_predicted', 'observed_rate']).to_csv(OUT/f'consensus_{suffix}.csv',index=False)
    boot = paired_bootstrap(consensus.label,{k:consensus[k] for k in columns},comparisons,n_boot=5000,seed=SEED,metric_names=('AUC',))
    boot.to_csv(OUT/f'paired_{suffix}.csv',index=False)
    return consensus, values


def retention(consensus, values):
    y = consensus.label.to_numpy()
    idx = np.random.default_rng(SEED).integers(0,len(y),(5000,len(y)))
    idx = idx[np.ptp(y[idx],axis=1)>0]
    models = ['P_nonT','P_full_raw','P_full_resid']
    boot = [bootstrap_scores(y,consensus[name].to_numpy(),idx)[:,0] for name in models]
    raw, adjusted = boot[1]-boot[0],boot[2]-boot[0]
    mask = raw>0
    lower,upper = np.quantile(adjusted[mask]/raw[mask],[.025,.975])
    start,unadjusted,resid = values.set_index('model').loc[models,'AUC']
    result = {'delta_raw':unadjusted-start,'delta_adjusted':resid-start,
              'retention':(resid-start)/(unadjusted-start),'lo':lower,'hi':upper,'draws':int(mask.sum())}
    write_json(OUT/'retention.json',result)


def stage1_stability():
    model = json.loads((RIDGE/'model_parameters.json').read_text(encoding='utf-8'))
    final = np.asarray(model['stage1']['coefficients'])
    fold = np.asarray([f['coefficients'] for f in model['outer_stage1']])
    sign = (np.sign(fold)==np.sign(final)).mean(axis=0)
    families = {'Topology':TOPOLOGY_FEATURES,
                'Nuclear phenotype':[f for f in DAPI_FEATURES if f not in TOPOLOGY_FEATURES],
                'Cellular morphology':[f for f in K17_FEATURES if f.startswith('k17_geometry')]}
    families['K17 signal organization'] = sorted(set(FEATURES).difference(*families.values()))
    weights = np.abs(np.vstack([fold,final]))
    fractions = weights / weights.sum(axis=1,keepdims=True)
    result = {'mean_sign':float(sign.mean()),'median_sign':float(np.median(sign))}
    for group, features in families.items():
        shares = fractions[:,[FEATURES.index(f) for f in features]].sum(axis=1)
        q1,median,q3 = np.quantile(shares[:-1],[.25,.5,.75])
        result[group] = dict(q1=q1,median=median,q3=q3,final=shares[-1])
    write_json(OUT/'stage1_families.json',result)
    pd.DataFrame({'feature':FEATURES,'sign_agreement':sign}).to_csv(OUT/'stage1_sign_agreement.csv',index=False)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    dev = load_cohort('development')
    complete = dev[dev.dapi_available_cells.eq(dev.n_cells)]
    cells = load_cells('development')
    assert len(complete)==199 and len(dev)==301
    pred = refit(cells[cells.pid.isin(dev.index)],dev)
    comparisons = [('P_full_raw','P_nonT'),('P_full_resid','P_nonT'),
                   ('P_full_raw','P_full_resid'),('P_T','P_nonT')]
    cons, points = report(pred,'301',comparisons)
    retention(cons,points)
    pred.to_csv(OUT/'oof_301.csv',index=False)
    stage1_stability()
    early_topology(cells,complete,OUT)


if __name__=='__main__':
    main()
