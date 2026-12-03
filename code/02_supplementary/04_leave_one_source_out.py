"""Refit the three-source internal-external cross-validation models."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from _context import RUN, iecv_source_rounds, input_path, manifest, write_json
from _context import (
    bootstrap_auc_ci,
    load_cells,
    FEATURES, PATIENT_SUMMARIES,
    patient_table_from_scores,
)

SEED = 20261018
OUT = RUN / 'iecv_301_75'


def fit_stage1(train):
    x = train[FEATURES].to_numpy(float)
    median = np.nanmedian(x,axis=0)
    x = np.where(np.isfinite(x),x,median)
    mean, scale = x.mean(axis=0), x.std(axis=0)
    scale[scale==0] = 1.0
    weight = 1.0 / train.groupby('pid').pid.transform('size')
    model = LogisticRegression(C=.3,class_weight='balanced',max_iter=5000)
    model.fit((x-mean)/scale,train.label,sample_weight=weight/weight.sum()*len(train))
    return model, median, mean, scale


def score_cells(stage, cells):
    model, median, mean, scale = stage
    values = cells[FEATURES].to_numpy(float)
    return model.decision_function((np.where(np.isfinite(values),values,median)-mean)/scale)


def predict(train, test):
    roster = train.drop_duplicates('pid').set_index('pid').label.sort_index()
    training_ids = roster.index.to_numpy()
    valid_ids = sorted(test.pid.unique())
    assert not set(training_ids).intersection(valid_ids)
    scores = np.full(len(train),np.nan)
    folds = StratifiedKFold(5,shuffle=True,random_state=SEED)
    for tr, va in folds.split(np.zeros(len(roster)),roster):
        fit = train[train.pid.isin(training_ids[tr])]
        mask = train.pid.isin(training_ids[va])
        scores[mask] = score_cells(fit_stage1(fit),train[mask])
    if not np.isfinite(scores).all():
        raise ValueError('Incomplete hospital training scores')
    threshold = float(np.percentile(scores[train.label.eq(0)],95))
    a = patient_table_from_scores(train,scores,threshold,training_ids)[PATIENT_SUMMARIES].to_numpy(float)
    b = patient_table_from_scores(test,score_cells(fit_stage1(train),test),threshold,valid_ids)[PATIENT_SUMMARIES].to_numpy(float)
    mean, scale = a.mean(axis=0), a.std(axis=0)
    scale[scale==0] = 1.0
    stage2 = LogisticRegression(C=1,class_weight='balanced',max_iter=5000)
    stage2.fit((a-mean)/scale,roster)
    return pd.Series(stage2.predict_proba((b-mean)/scale)[:,1],index=valid_ids), threshold


def main():
    repository = input_path('iecv')
    cohort = pd.concat(manifest().values())
    source = pd.read_csv(repository/'00_source_mapping_376.csv',usecols=['ID','True_Label','source_3hospital']).set_index('ID')
    pd.testing.assert_series_equal(cohort.clinical_id.map(source.True_Label),cohort.label,check_names=False)
    cells = load_cells()
    # Sort by numeric patient ID to keep the training folds deterministic.
    anonymized = cohort.reset_index().set_index('clinical_id').pid
    cells['pid'] = cells.pid.map(cohort.clinical_id)
    cells['source'] = cells.pid.map(source.source_3hospital)
    rounds, aliases = iecv_source_rounds(cohort.clinical_id.map(source.source_3hospital))
    rows, predicted = [], []
    for tag, training, heldout in rounds:
        training_sources = training.split('+')
        train = cells[cells.source.isin(training_sources)]
        test = cells[cells.source.eq(heldout)]
        p, threshold = predict(train,test.drop(columns='label'))
        y = test.groupby('pid').label.first().loc[p.index]
        auc,lo,hi,_ = bootstrap_auc_ci(y,p,n_boot=1000,seed=SEED)
        train_sources = '+'.join(f'Source {aliases[code]}' for code in training_sources)
        row = dict(round=tag,train_sources=train_sources,heldout_source=f'Source {aliases[heldout]}',
                   train_patients=train.pid.nunique(),
                   test_patients=len(p),test_UCpos=int(y.sum()),test_UCneg=int(y.eq(0).sum()),test_prevalence=y.mean(),
                   ROC_AUC=auc,AUC_L95=lo,AUC_U95=hi,PR_AUC=average_precision_score(y,p),
                   Brier=brier_score_loss(y,p),threshold_from_training=threshold,train_cells=len(train),
                   test_cells=len(test))
        print(f'Source {aliases[heldout]}: {len(p)} patients, AUC={auc:.3f}', flush=True)
        rows.append(row)
        predicted.append(pd.DataFrame({'pid':p.index.map(anonymized),'label':y.to_numpy(),'probability':p.to_numpy(),'round':tag}))
    OUT.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT/'performance.csv',index=False)
    pd.concat(predicted,ignore_index=True).to_csv(OUT/'predictions.csv',index=False)
    write_json(OUT/'provenance.json',{'seed':SEED,'folds':5,'rounds':3,'training_only':True})


if __name__=='__main__':
    main()
