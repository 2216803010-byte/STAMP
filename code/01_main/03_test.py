"""Apply a frozen STAMP model to a new cell feature table."""
from __future__ import annotations

import argparse
from importlib import import_module
import json
from pathlib import Path

import numpy as np
import pandas as pd

extract_code = import_module("01_extract")
train_code = import_module("02_train")

FEATURES = extract_code.FEATURES
PATIENT_SUMMARIES = extract_code.PATIENT_SUMMARIES
cohort_path, features_path = extract_code.cohort_path, extract_code.features_path
load_cohort, load_cells = extract_code.load_cohort, extract_code.load_cells
extraction_metadata = extract_code.extraction_metadata
cohort_provenance = extract_code.cohort_provenance
validate_cells, patient_sort_key = extract_code.validate_cells, extract_code.patient_sort_key
checksum, write_json = extract_code.checksum, extract_code.write_json
RIDGE, performance = train_code.RIDGE, train_code.performance
patient_table_from_scores = train_code.patient_table_from_scores


# Load the frozen parameters and score new patients

def lock(model):
    one,two = model['stage1'],model['stage2']
    if one['names']!=FEATURES or two['names']!=PATIENT_SUMMARIES:
        raise ValueError('Frozen feature or summary order does not match the 301/75 schema')
    values = {
        'panel': FEATURES, 'atypia_threshold': model['threshold'],
        'cell_imputation_median': one['imputation_median'],
        'cell_standardization_mean': one['mean'], 'cell_standardization_scale': one['scale'],
        'cell_coefficients_standardized': one['coefficients'], 'cell_intercept': one['intercept'],
        'patient_standardization_mean': two['mean'], 'patient_standardization_scale': two['scale'],
        'patient_coefficients_standardized': two['coefficients'], 'patient_intercept': two['intercept'],
    }
    for name, data in values.items():
        if name!='panel' and not np.all(np.isfinite(data)):
            raise ValueError(f'Non-finite model parameter: {name}')
    if np.any(np.asarray(one['scale'])<=0) or np.any(np.asarray(two['scale'])<=0):
        raise ValueError('Invalid standardization scale')
    return values


def locked_cell_scores(cells: pd.DataFrame, locked: dict) -> np.ndarray:
    panel = list(locked["panel"])
    if panel != list(FEATURES):
        raise ValueError("Locked panel order does not match the package feature schema")
    raw = cells[panel].to_numpy(dtype=float)
    median = np.asarray(locked["cell_imputation_median"], dtype=float)
    mean = np.asarray(locked["cell_standardization_mean"], dtype=float)
    scale = np.asarray(locked["cell_standardization_scale"], dtype=float)
    coef = np.asarray(locked["cell_coefficients_standardized"], dtype=float)
    imputed = np.where(np.isfinite(raw), raw, median)
    z = (imputed - mean) / scale
    return float(locked["cell_intercept"]) + z @ coef


def summarize_locked_patients(cells: pd.DataFrame, scores: np.ndarray, threshold: float) -> pd.DataFrame:
    table = patient_table_from_scores(cells, scores, threshold)
    missing = table[PATIENT_SUMMARIES].isna().any(axis=1)
    if missing.any():
        raise ValueError(f"Missing summaries for {int(missing.sum())} patients")
    return table


def sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    return 1.0 / (1.0 + np.exp(-np.clip(np.asarray(x, float), -709.0, 709.0)))


def locked_patient_probabilities(table: pd.DataFrame, locked: dict) -> tuple[np.ndarray, np.ndarray]:
    x = table[PATIENT_SUMMARIES].to_numpy(float)
    mean = np.asarray(locked["patient_standardization_mean"], dtype=float)
    scale = np.asarray(locked["patient_standardization_scale"], dtype=float)
    coef = np.asarray(locked["patient_coefficients_standardized"], dtype=float)
    z = (x - mean) / scale
    logit = float(locked["patient_intercept"]) + z @ coef
    return logit, np.asarray(sigmoid(logit), dtype=float)


def predict_locked_from_cells(cells: pd.DataFrame, locked: dict) -> pd.DataFrame:
    """Apply the frozen Stage 1 + locked threshold + frozen Stage 2.

    Use this path for frozen-model scoring of feature tables without labels.
    """
    scores = locked_cell_scores(cells, locked)
    table = summarize_locked_patients(cells, scores, float(locked["atypia_threshold"]))
    logit, probability = locked_patient_probabilities(table, locked)
    out = table.reset_index()
    out["patient_logit"] = logit
    out["probability"] = probability
    return out


# Paper cohort evaluation

def evaluate():
    model=json.loads((RIDGE/'model_parameters.json').read_text(encoding='utf-8'))
    metadata = extraction_metadata()
    if cohort_provenance(model['training']) != cohort_provenance(metadata):
        raise ValueError('Frozen training and the evaluation cohort source are from different revisions')
    if model['training']['feature_sha256']!=metadata['sha256']['development']['features']:
        raise ValueError('The frozen model comes from a different extraction run')
    if checksum(features_path('evaluation'))!=metadata['sha256']['evaluation']['features']:
        raise ValueError('Evaluation features have changed since extraction')
    cells=load_cells('evaluation',with_labels=False)
    predictions=predict_locked_from_cells(cells,lock(model)).set_index('patient_id')

    # Join reference diagnoses only after inference is complete.
    if checksum(cohort_path('evaluation'))!=metadata['sha256']['evaluation']['cohort']:
        raise ValueError('Evaluation outcomes have changed since extraction')
    evaluation=load_cohort('evaluation')
    validate_cells(cells,evaluation,check_labels=False)
    ids=sorted(evaluation.index,key=patient_sort_key)
    predictions=predictions.loc[ids]
    frame=evaluation.loc[ids,['label']].assign(full=predictions.probability).rename_axis('pid')
    frame.to_csv(RIDGE/'ridge_evaluation.csv')
    predictions[PATIENT_SUMMARIES].to_csv(RIDGE/'final_evaluation_summaries.csv',index_label='pid')
    result=performance(frame)
    write_json(RIDGE/'evaluation_metrics.json',result)
    print(json.dumps(result,indent=2),flush=True)


def score_feature_table(path, model_path, output, metrics_path):
    cells = extract_code.read_feature_table(path)
    model = json.loads(model_path.read_text(encoding="utf-8"))
    predictions = predict_locked_from_cells(
        cells.drop(columns=["label"], errors="ignore"), lock(model),
    )
    result = None
    if "label" in cells:
        labels = extract_code.validate_binary_labels(cells)
        predictions["label"] = predictions["patient_id"].map(labels)
        if len(set(labels.values())) == 2:
            result = performance(predictions.rename(columns={"probability": "full"}))
        elif metrics_path is not None:
            raise ValueError("Computing labeled test metrics requires both positive and negative patients.")
    elif metrics_path is not None:
        raise ValueError("--metrics requires a label column in the test feature table.")
    output.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(output, index=False)
    print(f"Scored {len(predictions)} patients. Predictions: {output}")
    if result is not None:
        if metrics_path is not None:
            write_json(metrics_path, result)
        print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--features", type=Path, help="Test CSV or CSV.GZ; label column is optional")
    mode.add_argument("--paper", action="store_true", help="Evaluate the fixed 75-patient paper cohort")
    parser.add_argument("--model", type=Path, default=Path("model_parameters.json"))
    parser.add_argument("--output", type=Path, default=Path("patient_predictions.csv"))
    parser.add_argument("--metrics", type=Path, help="Optional JSON output for labeled test metrics")
    args = parser.parse_args()
    try:
        if args.paper:
            evaluate()
        else:
            score_feature_table(args.features, args.model, args.output, args.metrics)
    except (ValueError, OSError, KeyError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
