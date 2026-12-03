from __future__ import annotations

import math
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


SEED = 20260923
CELL_C = 0.30
PATIENT_C = 1.0
ATYPIA_PERCENTILE = 95.0

CELL_FEATURES = [
    "dapi_geometry_area_frac", "dapi_geometry_circularity",
    "dapi_intensity_cv", "dapi_intensity_entropy", "dapi_H1_Mean_P001",
    "k17_intensity_mean", "k17_geometry_obj_px", "k17_geometry_circularity",
    "k17_texture_glcm_correlation", "k17_H0_Raw_Count_P001",
    "TopoV2_Q70_HoleAreaPeripheralFraction", "Legacy_H0_Mean_P005",
    "dapi_H1_Raw_Count_P001", "dapi_H0_Raw_Count_P001",
    "dapi_Beta1_AUC_I020", "Texture_GLCM_Energy_d1",
    "TopoV2_EulerDensity_Mean", "TopoV2_H1AreaShare",
    "k17_texture_local_std", "k17_geometry_eccentricity",
]

PATIENT_FEATURES = [
    "s_mean", "s_top5", "s_bot5", "s_top10pct", "s_bot10pct", "s_sd",
    "n_cells", "n_atyp", "frac_atyp", "at_least_5_atypical",
]


def _label_of(label_of: dict, pid) -> int:
    """Look up a patient label by a pseudonymous patient ID or by integer ID."""
    if pid in label_of:
        return int(label_of[pid])
    return int(label_of[int(pid)])


def patient_balanced_weights(cells: pd.DataFrame, label_of: dict) -> np.ndarray:
    counts = cells.groupby("pid").size().to_dict()
    pids = sorted(cells.pid.unique())
    class_counts = Counter(_label_of(label_of, pid) for pid in pids)
    n_patients = len(pids)
    weights = np.asarray([
        (1.0 / counts[pid]) * (n_patients / (2.0 * class_counts[_label_of(label_of, pid)]))
        for pid in cells.pid.to_numpy()
    ], dtype=float)
    return weights / weights.mean()


def new_cell_model(seed: int) -> Pipeline:
    return Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("sc", StandardScaler()),
        ("clf", LogisticRegression(
            C=CELL_C, penalty="l2", solver="lbfgs", max_iter=30000,
            random_state=seed,
        )),
    ])


def fit_cell_model(cells: pd.DataFrame, label_of: dict[int, int], seed: int) -> Pipeline:
    model = new_cell_model(seed)
    y = np.asarray([_label_of(label_of, pid) for pid in cells.pid], dtype=int)
    model.fit(
        cells[CELL_FEATURES], y,
        clf__sample_weight=patient_balanced_weights(cells, label_of),
    )
    return model


def new_ridge_patient_model(seed: int) -> Pipeline:
    return Pipeline([
        ("sc", StandardScaler()),
        ("clf", LogisticRegression(
            C=PATIENT_C, penalty="l2", solver="lbfgs", class_weight="balanced",
            max_iter=20000, random_state=seed,
        )),
    ])


def summarize_one(pid: int, values: np.ndarray, threshold: float) -> dict[str, float]:
    s = np.sort(np.asarray(values, dtype=float))
    if len(s) == 0 or not np.isfinite(s).all():
        raise ValueError(f"Invalid cell scores for patient {pid}")
    n = len(s)
    k5 = min(5, n)
    k10 = max(1, int(math.ceil(0.10 * n)))
    n_atyp = int(np.sum(s >= threshold))
    return {
        "pid": pid, "s_mean": float(s.mean()),
        "s_top5": float(s[-k5:].mean()), "s_bot5": float(s[:k5].mean()),
        "s_top10pct": float(s[-k10:].mean()), "s_bot10pct": float(s[:k10].mean()),
        "s_sd": float(s.std(ddof=0)), "n_cells": float(n),
        "n_atyp": float(n_atyp), "frac_atyp": float(n_atyp / n),
        "at_least_5_atypical": float(n_atyp >= 5),
    }


def summarize_frame(scores: pd.DataFrame, threshold: float) -> pd.DataFrame:
    required = {"pid", "cell_score"}
    if not required.issubset(scores.columns):
        raise ValueError(f"Missing score columns: {sorted(required - set(scores.columns))}")
    rows = [
        summarize_one(pid, group.cell_score.to_numpy(float), threshold)
        for pid, group in scores.groupby("pid", sort=True)
    ]
    return pd.DataFrame(rows)


def patient_table(
    cells: pd.DataFrame, scores: np.ndarray, order: list[int], threshold: float,
) -> pd.DataFrame:
    paired = pd.DataFrame({"pid": cells.pid.to_numpy(), "cell_score": np.asarray(scores, float)})
    table = summarize_frame(paired, threshold).set_index("pid").reindex(order)
    if table.isna().any().any():
        raise ValueError("Patient summary table is incomplete")
    return table
