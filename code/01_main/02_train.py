"""Train STAMP from a labeled cell feature table or reproduce the paper model."""
from __future__ import annotations

import argparse
from collections import Counter
from importlib import import_module
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

extract_code = import_module("01_extract")

FEATURES = extract_code.FEATURES
PATIENT_SUMMARIES = extract_code.PATIENT_SUMMARIES
RUN, SEED, SETTINGS = extract_code.RUN, extract_code.SEED, extract_code.SETTINGS
cohort_path, features_path = extract_code.cohort_path, extract_code.features_path
load_cohort, load_cells = extract_code.load_cohort, extract_code.load_cells
extraction_metadata = extract_code.extraction_metadata
cohort_provenance = extract_code.cohort_provenance
validate_cells = extract_code.validate_cells
checksum, write_json = extract_code.checksum, extract_code.write_json
label_map, patient_sort_key = extract_code.label_map, extract_code.patient_sort_key


# Stage 1 cell scoring

CELL_C = 0.30


def patient_balanced_weights(cells: pd.DataFrame, labels: dict[str, int]) -> np.ndarray:
    counts = cells.groupby("pid").size().to_dict()
    pids = sorted(cells["pid"].unique(), key=patient_sort_key)
    class_counts = Counter(labels[str(pid)] for pid in pids)
    n_patients = len(pids)
    weights = np.asarray(
        [
            (1.0 / counts[str(pid)]) * (n_patients / (2.0 * class_counts[labels[str(pid)]]))
            for pid in cells["pid"].to_numpy()
        ],
        dtype=float,
    )
    return weights / weights.mean()


def new_cell_model(seed: int) -> Pipeline:
    return Pipeline(
        [
            ("imp", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("sc", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    C=CELL_C,
                    penalty="l2",
                    solver="lbfgs",
                    max_iter=30000,
                    random_state=seed,
                ),
            ),
        ]
    )


def fit_cell_model(
    cells: pd.DataFrame,
    labels: dict[str, int],
    features: list[str] | None = None,
    seed: int = 20260923,
) -> Pipeline:
    features = list(features or FEATURES)
    model = new_cell_model(seed)
    y = np.asarray([labels[str(pid)] for pid in cells["pid"]], dtype=int)
    model.fit(cells[features], y, clf__sample_weight=patient_balanced_weights(cells, labels))
    return model


def score_cells(model: Pipeline, cells: pd.DataFrame, features: list[str] | None = None) -> np.ndarray:
    features = list(features or FEATURES)
    return np.asarray(model.decision_function(cells[features]), dtype=float)


# Patient-level summaries

def summarize_scores(values: np.ndarray, threshold: float) -> dict[str, float]:
    s = np.sort(np.asarray(values, dtype=float))
    if len(s) == 0 or not np.isfinite(s).all():
        raise ValueError("Invalid cell-score vector")
    n = len(s)
    k5 = min(5, n)
    k10 = max(1, int(math.ceil(0.10 * n)))
    n_atyp = int(np.sum(s >= threshold))
    return {
        "s_mean": float(s.mean()),
        "s_top5": float(s[-k5:].mean()),
        "s_bot5": float(s[:k5].mean()),
        "s_top10pct": float(s[-k10:].mean()),
        "s_bot10pct": float(s[:k10].mean()),
        "s_sd": float(s.std(ddof=0)),
        "n_cells": float(n),
        "n_atyp": float(n_atyp),
        "frac_atyp": float(n_atyp / n),
        "at_least_5_atypical": float(n_atyp >= 5),
    }


def patient_table_from_scores(
    cells: pd.DataFrame,
    scores: np.ndarray,
    threshold: float,
    order: list[str] | None = None,
) -> pd.DataFrame:
    paired = pd.DataFrame({"pid": cells["pid"].to_numpy(), "score": np.asarray(scores, float)})
    rows = []
    for pid, group in paired.groupby("pid", sort=False):
        row = summarize_scores(group["score"].to_numpy(float), threshold)
        row["patient_id"] = str(pid)
        rows.append(row)
    table = pd.DataFrame(rows).set_index("patient_id")
    if order is not None:
        table = table.reindex([str(p) for p in order])
    return table


# Stage 2 patient model

PATIENT_C = 1.0


def new_patient_model(seed: int = 20260923) -> Pipeline:
    return Pipeline(
        [
            ("sc", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    C=PATIENT_C,
                    penalty="l2",
                    solver="lbfgs",
                    class_weight="balanced",
                    max_iter=20000,
                    random_state=seed,
                ),
            ),
        ]
    )


def fit_patient_model(
    table: pd.DataFrame,
    labels: dict[str, int],
    features: list[str] | None = None,
    seed: int = 20260923,
) -> Pipeline:
    features = list(features or PATIENT_SUMMARIES)
    model = new_patient_model(seed)
    y = np.asarray([labels[str(pid)] for pid in table.index], dtype=int)
    model.fit(table[features], y)
    return model


# Patient-grouped cross-fitting

def outer_folds(pids: list[str], y: np.ndarray, seed: int, n_splits=5, n_repeats=5):
    cv = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    return list(cv.split(np.zeros(len(pids)), y))


def crossfit_cell_scores(
    cells: pd.DataFrame,
    labels: dict[str, int],
    seed: int,
    features: list[str] | None = None,
    n_splits: int = 5,
):
    """Return patient-out-of-fold cell scores for every cell in *cells*.

    The split is over patients, never cells. Imputation, scaling and the
    Stage-1 coefficients are fitted only on the inner-training patients.
    """
    features = list(features or FEATURES)
    cells = cells.reset_index(drop=True)
    pids = np.asarray(sorted(cells["pid"].unique(), key=patient_sort_key), dtype=object)
    y = np.asarray([labels[str(pid)] for pid in pids], dtype=int)
    scores = np.full(len(cells), np.nan, dtype=float)
    fold_id = np.full(len(cells), -1, dtype=int)
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for k, (train_idx, valid_idx) in enumerate(cv.split(np.zeros(len(pids)), y)):
        train_ids = set(pids[train_idx])
        valid_ids = set(pids[valid_idx])
        train_cells = cells[cells["pid"].isin(train_ids)]
        valid_mask = cells["pid"].isin(valid_ids).to_numpy()
        model = fit_cell_model(train_cells, labels, features, seed)
        scores[valid_mask] = score_cells(model, cells.loc[valid_mask], features)
        fold_id[valid_mask] = k
    if not np.isfinite(scores).all() or np.any(fold_id < 0):
        raise RuntimeError("Incomplete inner cross-fitted cell scores")
    return cells, scores, fold_id


# Metrics and patient bootstrap

def metrics(y, probability) -> dict[str, float]:
    y = np.asarray(y, dtype=int)
    raw = np.asarray(probability, dtype=float)
    # AUC is rank-based; do not clip a continuous score before ranking it.
    auc = float(roc_auc_score(y, raw))
    p = np.clip(raw, 1e-6, 1 - 1e-6)
    return {
        "AUC": auc,
        "PR_AUC": float(average_precision_score(y, p)),
        "Brier": float(brier_score_loss(y, p)),
        "LogLoss": float(log_loss(y, p)),
        "mean_predicted": float(np.mean(p)),
        "observed_rate": float(np.mean(y)),
        "n": int(len(y)),
        "events": int(y.sum()),
    }


def metric_value(y, p, name: str) -> float:
    y = np.asarray(y, int)
    p = np.asarray(p, float)
    if name == "AUC":
        return float(roc_auc_score(y, p))
    if name == "PR_AUC":
        return float(average_precision_score(y, p))
    if name == "Brier":
        return float(brier_score_loss(y, p))
    if name == "LogLoss":
        return float(log_loss(y, np.clip(p, 1e-6, 1 - 1e-6)))
    raise ValueError(name)


def bootstrap_metric(y, p, idx, metric_name="AUC") -> float:
    yy = np.asarray(y, int)[idx]
    pp = np.asarray(p, float)[idx]
    if len(np.unique(yy)) < 2:
        return float("nan")
    return metric_value(yy, pp, metric_name)


def bootstrap_auc_ci(y, p, n_boot=5000, seed=20260923):
    y = np.asarray(y, int)
    p = np.asarray(p, float)
    rng = np.random.default_rng(seed)
    vals = []
    n = len(y)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if len(np.unique(y[idx])) < 2:
            continue
        vals.append(metric_value(y[idx], p[idx], "AUC"))
    vals = np.asarray(vals, float)
    return (
        float(metric_value(y, p, "AUC")),
        float(np.percentile(vals, 2.5)),
        float(np.percentile(vals, 97.5)),
        float(np.std(vals, ddof=1)),
    )


def paired_bootstrap(y, predictions: dict[str, np.ndarray], comparisons, n_boot=5000, seed=20260923,
                     metric_names=("AUC", "Brier", "LogLoss", "PR_AUC")):
    y = np.asarray(y, int)
    preds = {name: np.asarray(value, float) for name, value in predictions.items()}
    point = {name: metrics(y, p) for name, p in preds.items()}
    rng = np.random.default_rng(seed)
    n = len(y)
    rows = []
    for left, right in comparisons:
        for metric_name in ("AUC", "Brier", "LogLoss", "PR_AUC"):
            if metric_name not in metric_names:
                # Advance the original random stream so retained CIs match the archived analysis.
                rng.integers(0, n, (n_boot, n))
                continue
            diff_point = point[left][metric_name] - point[right][metric_name]
            vals = []
            for _ in range(n_boot):
                idx = rng.integers(0, n, n)
                a = bootstrap_metric(y, preds[left], idx, metric_name)
                b = bootstrap_metric(y, preds[right], idx, metric_name)
                if np.isfinite(a) and np.isfinite(b):
                    vals.append(a - b)
            vals = np.asarray(vals, float)
            rows.append(
                {
                    "Comparison": f"{left} - {right}",
                    "Metric": metric_name,
                    "Delta": float(diff_point),
                    "CI_low": float(np.percentile(vals, 2.5)) if len(vals) else float("nan"),
                    "CI_high": float(np.percentile(vals, 97.5)) if len(vals) else float("nan"),
                    "n_boot": int(len(vals)),
                }
            )
    return pd.DataFrame(rows)


def paired_cluster_bootstrap_auc(
    frame: pd.DataFrame,
    y_col: str,
    p1_col: str,
    p2_col: str,
    cluster_col: str,
    n_boot=2000,
    seed=20261031,
):
    """Cluster bootstrap for paired AUCs (resample clusters with replacement)."""
    rng = np.random.default_rng(seed)
    clusters = np.asarray(sorted(frame[cluster_col].unique()))
    y = frame[y_col].to_numpy(int)
    p1 = frame[p1_col].to_numpy(float)
    p2 = frame[p2_col].to_numpy(float)
    groups = frame.groupby(cluster_col).indices
    vals = []
    for _ in range(n_boot):
        pick = rng.choice(clusters, len(clusters), replace=True)
        idx = np.concatenate([groups[c] for c in pick])
        if len(np.unique(y[idx])) < 2:
            continue
        vals.append(
            [
                metric_value(y[idx], p1[idx], "AUC"),
                metric_value(y[idx], p2[idx], "AUC"),
            ]
        )
    arr = np.asarray(vals, float)
    return arr


# Training and paper analysis

RIDGE = RUN/'ridge_301_75'


def fitted_training_summary(cells, labels, order, features, inner_seed, *,
                            seed=SEED, n_inner_folds=None, cell_threshold_percentile=None):
    n_folds = SETTINGS["n_inner_folds"] if n_inner_folds is None else n_inner_folds
    percentile = SETTINGS["cell_threshold_percentile"] if cell_threshold_percentile is None else cell_threshold_percentile
    inner, scores, folds = crossfit_cell_scores(cells, labels, inner_seed, features, n_folds)
    threshold = float(np.percentile(scores[inner.label.eq(0)], percentile))
    table = patient_table_from_scores(inner,scores,threshold,order)
    stage1 = fit_cell_model(cells,labels,features,seed)
    return table, stage1, threshold, scores, folds


def summarize_fold(train, valid, labels, train_ids, valid_ids, features, inner_seed):
    training, stage1, threshold, scores, folds = fitted_training_summary(train,labels,train_ids,features,inner_seed)
    validation_scores = score_cells(stage1,valid,features)
    validation = patient_table_from_scores(valid,validation_scores,threshold,valid_ids)
    return training, validation, stage1, threshold, scores, folds, validation_scores


def parameters(model, names):
    scaler, clf = model.named_steps['sc'], model.named_steps['clf']
    data = dict(names=list(names),mean=scaler.mean_.tolist(),scale=scaler.scale_.tolist(),
                coefficients=clf.coef_[0].tolist(),intercept=float(clf.intercept_[0]))
    if 'imp' in model.named_steps:
        data['imputation_median']=model.named_steps['imp'].statistics_.tolist()
    return data


def performance(predictions):
    value = metrics(predictions.label,predictions.full)
    value.pop("LogLoss")
    value['AUC_CI'] = bootstrap_auc_ci(predictions.label,predictions.full,
                                      n_boot=SETTINGS['auc_bootstrap'],seed=SEED)
    return value


def training():
    assert (CELL_C,PATIENT_C)==(SETTINGS['cell_C'],SETTINGS['patient_C'])
    metadata = extraction_metadata()
    provenance = cohort_provenance(metadata)
    feature_sha = checksum(features_path('development'))
    if metadata['sha256']['development'] != {'features':feature_sha,'cohort':checksum(cohort_path('development'))}:
        raise ValueError('Development input has changed since extraction')
    development = load_cohort('development')
    cells = load_cells('development')
    validate_cells(cells,development)
    labels=label_map(cells)
    ids=sorted(development.index,key=patient_sort_key)
    RIDGE.mkdir(parents=True,exist_ok=True)
    rows, outer_stage1, outer_stage2 = [], [], []
    folds=outer_folds(ids,[labels[p] for p in ids],SEED,SETTINGS['n_outer_folds'],SETTINGS['n_outer_repeats'])
    for i,(tr,va) in enumerate(folds):
        train_ids,valid_ids=[ids[k] for k in tr],[ids[k] for k in va]
        train_cells=cells[cells.pid.isin(train_ids)]
        valid_cells=cells[cells.pid.isin(valid_ids)]
        train,valid,stage1,*_ = summarize_fold(train_cells,valid_cells,labels,train_ids,valid_ids,FEATURES,
                                              SEED+SETTINGS['inner_seed_step']+i)
        stage2=fit_patient_model(train,labels,PATIENT_SUMMARIES,SEED)
        rows.append(pd.DataFrame({'pid':valid_ids,'label':[labels[p] for p in valid_ids],
                    'full':stage2.predict_proba(valid[PATIENT_SUMMARIES])[:,1],
                    'repeat':i//SETTINGS['n_outer_folds'],'fold':i%SETTINGS['n_outer_folds']}))
        outer_stage1.append(parameters(stage1,FEATURES))
        outer_stage2.append({'repeat': i // SETTINGS['n_outer_folds'], 'fold': i % SETTINGS['n_outer_folds'],
                             **dict(zip(PATIENT_SUMMARIES, stage2.named_steps['clf'].coef_[0], strict=True))})
        print(f'Ridge outer fold {i+1}/{len(folds)}',flush=True)
    by_fold=pd.concat(rows,ignore_index=True)
    assert by_fold.groupby('pid').size().eq(SETTINGS['n_outer_repeats']).all()
    oof=by_fold.groupby(['pid','label'],as_index=False).full.mean()

    train,stage1,threshold,cell_oof,fold_id=fitted_training_summary(cells,labels,ids,FEATURES,SETTINGS['final_inner_seed'])
    stage2=fit_patient_model(train,labels,PATIENT_SUMMARIES,SEED)
    by_fold.to_csv(RIDGE/'ridge_by_fold.csv',index=False)
    pd.DataFrame(outer_stage2).to_csv(RIDGE/'outer_stage2_coefficients.csv', index=False)
    oof.to_csv(RIDGE/'ridge_development.csv',index=False)
    train.to_csv(RIDGE/'final_development_summaries.csv',index_label='pid')
    cells[['pid','cell_id','label']].assign(role='development_oof',score=cell_oof,inner_fold=fold_id).to_csv(
        RIDGE/'cell_scores.csv',index=False)
    result=performance(oof)
    write_json(RIDGE/'development_metrics.json',result)
    write_json(RIDGE/'model_parameters.json',{
        'stage1':parameters(stage1,FEATURES),'stage2':parameters(stage2,PATIENT_SUMMARIES),
        'threshold':threshold,'outer_stage1':outer_stage1,
        'training':{'patients':len(ids),'cells':len(cells),'seed':SEED,'feature_origin':metadata['origin'],
                    'feature_sha256':feature_sha, **provenance}})
    print(json.dumps(result,indent=2),flush=True)


def train_feature_table(path, model_path, seed, inner_folds):
    cells = extract_code.read_feature_table(path)
    labels = extract_code.validate_binary_labels(cells)
    ids = sorted(labels, key=patient_sort_key)
    counts = Counter(labels.values())
    if any(counts[label] < inner_folds for label in (0, 1)):
        raise ValueError(f"Training with {inner_folds} inner folds requires at least "
                         f"{inner_folds} patients per class. Got {counts[0]} negative and {counts[1]} positive.")
    train, stage1, threshold, _, _ = fitted_training_summary(
        cells, labels, ids, FEATURES, (seed + 1000) % (2**32),
        seed=seed, n_inner_folds=inner_folds, cell_threshold_percentile=95,
    )
    stage2 = fit_patient_model(train, labels, PATIENT_SUMMARIES, seed)
    write_json(model_path, {
        "stage1": parameters(stage1, FEATURES),
        "stage2": parameters(stage2, PATIENT_SUMMARIES),
        "threshold": threshold,
        "training": {"patients": len(ids), "cells": len(cells), "seed": seed,
                     "inner_folds": inner_folds, "feature_sha256": checksum(path)},
    })
    print(f"Fitted STAMP on {len(ids)} patients and {len(cells)} cells. Model: {model_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--features", type=Path, help="Training CSV or CSV.GZ with 20 features, pid and label")
    mode.add_argument("--paper", action="store_true", help="Run the fixed paper development analysis")
    parser.add_argument("--model", type=Path, default=Path("model_parameters.json"))
    parser.add_argument("--seed", type=int, default=20260923)
    parser.add_argument("--inner-folds", type=int, default=5, help="Patient folds for user-supplied feature tables")
    args = parser.parse_args()
    if args.inner_folds < 2:
        parser.error("--inner-folds must be at least 2")
    if not 0 <= args.seed < 2**32:
        parser.error("--seed must be between 0 and 4294967295")
    try:
        if args.paper:
            training()
        else:
            train_feature_table(args.features, args.model, args.seed, args.inner_folds)
    except (ValueError, OSError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
