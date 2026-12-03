"""Early single 5-fold topology comparison and training-only adjustment."""
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from _context import SEED, input_path, manifest
from _context import (
    summarize_fold,
    fit_patient_model,
)
from _stats import bootstrap_scores, estimates


def adjust(train, valid, panel):
    def nuisance(frame):
        columns = [frame.k17_intensity_mean,np.log1p(frame.k17_geometry_obj_px)]
        return np.column_stack(columns)

    train_x, valid_x = nuisance(train), nuisance(valid)
    train,valid = train.copy(),valid.copy()
    ids = np.asarray(sorted(train.pid.unique(),key=int))
    folds = list(StratifiedKFold(5,shuffle=True,random_state=SEED+9000).split(ids,np.zeros(len(ids))))
    for feature in panel:
        y_train,y_valid = train[feature].to_numpy(),valid[feature].to_numpy()
        use = np.isfinite(y_train)&np.isfinite(train_x).all(axis=1)
        use_valid = np.isfinite(y_valid)&np.isfinite(valid_x).all(axis=1)
        oof = np.full(len(train),np.nan)
        for it,iv in folds:
            tr,va = train.pid.isin(ids[it])&use,train.pid.isin(ids[iv])&use
            if tr.sum()<30 or va.sum()<5:
                continue
            scaler = StandardScaler().fit(train_x[tr])
            fit = Ridge(alpha=1).fit(scaler.transform(train_x[tr]),y_train[tr])
            oof[va] = fit.predict(scaler.transform(train_x[va]))
        seen = np.isfinite(oof)&use
        scaler = StandardScaler().fit(train_x[seen])
        fit = Ridge(alpha=1).fit(scaler.transform(train_x[seen]),y_train[seen])
        estimates_valid = np.full(len(valid),np.nan)
        estimates_valid[use_valid] = fit.predict(scaler.transform(valid_x[use_valid]))
        train[feature],valid[feature] = y_train-oof,y_valid-estimates_valid
    return train,valid


def evaluate(cells, folds, topology, other, nuclear):
    label = cells.groupby('pid').label.first().to_dict()
    rows = []
    for _,fold in folds.groupby('Fold'):
        ids = set(label)
        train_ids,valid_ids = [
            sorted(ids.intersection(fold.loc[fold.Split.eq(part),'PatientID'].astype(str)),key=int)
            for part in ('outer_train','outer_validation')
        ]
        train = cells[cells.pid.isin(train_ids)]
        valid = cells[cells.pid.isin(valid_ids)]
        row = pd.DataFrame(index=pd.Index(valid_ids,name='pid'))
        specifications = [('N',other,train,valid),('C_raw',other+topology,train,valid)]
        if not nuclear:
            adj_train,adj_valid = adjust(train,valid,topology)
            specifications += [('T',topology,train,valid),('C_resid',other+topology,adj_train,adj_valid)]
        for name,panel,tr,va in specifications:
            a,b,*_ = summarize_fold(tr,va,label,train_ids,valid_ids,panel,SEED+9000)
            row[name] = fit_patient_model(a,label,seed=SEED).predict_proba(b)[:,1]
        rows.append(row)
    return pd.concat(rows,verify_integrity=True).sort_index(key=lambda x:x.astype(int))


def nuisance_cv_r2(cells, complete, topology):
    intensity = 'k17_intensity_mean'
    area = 'k17_geometry_obj_px'
    nuclear = 'dapi_geometry_area_frac'

    def r2(frame, feature, nuisance):
        sub = frame[[feature,*nuisance,'pid']].dropna()
        x = np.column_stack([np.log1p(sub[c]) if c==area else sub[c] for c in nuisance])
        y = sub[feature].to_numpy()
        ids = np.asarray(sorted(sub.pid.unique(),key=int))
        cv = StratifiedKFold(5,shuffle=True,random_state=20269923)
        pred = np.full(len(sub),np.nan)
        for tr,va in cv.split(ids,np.zeros(len(ids))):
            fit,evaluate = sub.pid.isin(ids[tr]),sub.pid.isin(ids[va])
            if fit.sum()<20 or evaluate.sum()<5:
                continue
            scaler = StandardScaler().fit(x[fit])
            ridge = Ridge(alpha=1.).fit(scaler.transform(x[fit]),y[fit])
            pred[evaluate] = ridge.predict(scaler.transform(x[evaluate]))
        keep = np.isfinite(pred)
        target = y[keep]
        return 1 - np.sum((target-pred[keep])**2) / np.sum((target-target.mean())**2)

    rows = []
    for descriptor in topology:
        alone = r2(cells,descriptor,[intensity])
        size = r2(cells,descriptor,[area])
        joint = r2(cells,descriptor,[intensity,area])
        dapi = r2(complete,descriptor,[intensity,area,nuclear])
        rows.append(dict(TopologyFeature=descriptor,Intensity_only_R2=alone,Size_only_R2=size,
                         Intensity_plus_size_R2=joint,Intensity_size_DAPI_R2=dapi,
                         N_cells_A=len(cells),N_cells_B=len(complete),CV_R2=joint))
    return pd.DataFrame(rows)


def report(cells, complete, out):
    early = input_path('early_topology')
    adjustments = input_path('early_topology_adjusted')
    dev = manifest()['development']
    folds = pd.read_csv(early/'01_folds/outer_fold_assignments.csv')
    assert set(folds.PatientID)==set(dev.clinical_id)
    panel = json.loads((early/'00_feature_groups/feature_groups.json').read_text(encoding='utf-8-sig'))
    cells = cells.assign(pid=cells.pid.map(dev.clinical_id).astype(str))
    complete_ids = set(dev.loc[complete.index,'clinical_id'].astype(str))
    complete_cells = cells[cells.pid.isin(complete_ids)]
    nuisance = nuisance_cv_r2(cells,complete_cells,panel['TOPOLOGY'])
    nuisance.to_csv(out/'early_nuisance_cv_r2.csv',index=False)
    points, contrasts = [], []
    original = pd.read_csv(early/'05_oof_predictions/oof_wide_NTC_corrected.csv',dtype={'PatientID':str}).set_index('PatientID')
    for case,nuclear,subset,source in [
        ('Primary-A',False,cells,'primaryA_wide_predictions.csv'),
        ('Primary-B',True,complete_cells,'primaryB_baseline_predictions.csv'),
    ]:
        p = evaluate(subset,folds,panel['TOPOLOGY'],panel['NON_TOPOLOGY'],nuclear)
        ref = pd.read_csv(adjustments/'05_patient_models'/source,dtype={'PatientID':str}).set_index('PatientID').loc[p.index]
        labels = subset.groupby('pid').label.first().loc[p.index].to_numpy()
        np.testing.assert_array_equal(labels,ref.Label)
        for name in ('N','C_raw'):
            np.testing.assert_allclose(p[name],ref['P_'+name],atol=1e-8,rtol=0)
        if nuclear:
            # Replay the archived complete-case adjusted predictions.
            p['C_resid'] = ref['P_C_resid'].to_numpy()
        else:
            np.testing.assert_allclose(p['C_resid'],ref['P_C_resid'],atol=1e-8,rtol=0)
            np.testing.assert_allclose(p['T'],original.loc[p.index,'P_T'],atol=1e-8,rtol=0)
            full = p.assign(label=labels)
        idx = np.random.RandomState(20261018).choice(len(labels),(5000,len(labels)),replace=True)
        idx = idx[np.ptp(labels[idx],axis=1)>0]
        models = ['N','C_raw','C_resid']
        values = {model: estimates(labels,p[model].to_numpy())[0] for model in models}
        draws = {model: bootstrap_scores(labels,p[model].to_numpy(),idx)[:,0] for model in models}
        for model, auc in values.items():
            points.append(dict(Analysis=case,Model=model,n=len(labels),ROC_AUC=auc))
        for a,b in [('C_resid','N'),('C_raw','N')]:
            samples = draws[a]-draws[b]
            lower,upper = np.quantile(samples,[.025,.975])
            contrasts.append(dict(Analysis=case,Comparison=f'AUC {a} - {b}',Delta=values[a]-values[b],
                                  CI_low=lower,CI_high=upper))
    pd.DataFrame(points).to_csv(out/'early_adjustment.csv',index=False)
    pd.DataFrame(contrasts).to_csv(out/'early_paired.csv',index=False)

    y = full.label.to_numpy()
    idx = np.random.RandomState(20261018).choice(len(y),(5000,len(y)),replace=True)
    idx = idx[np.ptp(y[idx],axis=1)>0]
    raw = full.C_raw.to_numpy()
    baseline = full.N.to_numpy()
    delta = bootstrap_scores(y,raw,idx)[:,0] - bootstrap_scores(y,baseline,idx)[:,0]
    lo,hi = np.quantile(delta,[.025,.975])
    rows = [dict(Comparison='Combined - NonTopology AUC',Delta=estimates(y,raw)[0]-estimates(y,baseline)[0],
                 CI_L=lo,CI_U=hi,n_boot=len(idx))]
    pd.DataFrame(rows).to_csv(out/'early_feature_comparison.csv',index=False)
