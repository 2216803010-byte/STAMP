"""Extract the 20 STAMP descriptors from a single cell or replay the paper cohort."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
import math
import os
from pathlib import Path
import re
from zipfile import ZipFile

for _key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_key, "1")

import numpy as np
import pandas as pd


# Run settings

# Defaults for the archived-paper commands and optional supplemental analyses.
# Single-image extraction and user-supplied feature tables need no input settings.
DEFAULT_SETTINGS = {
    "workbook": "inputs/STAMP_301-75_患者名单.xlsx",
    "archive": "inputs/STAMP_301-75_全文修订.zip",
    "k17": "inputs/K17",
    "dapi": "inputs/DAPI",
    "clinical_book": "inputs/合2 082227.xlsx",
    "clinical_audit": "inputs/STAMP_clinical_final_audit_v3_3",
    "clinical_validation": "inputs/STAMP_Clinical_Validation_FINAL",
    "iecv": "inputs/STAMP_three_hospital_IECV",
    "patient_source": "inputs/patient_source.csv",
    "final_revision_data": "inputs/data",
    "sampling_data": "inputs/K17_patient_multicell_validation",
    "early_topology": "inputs/STAMP_Topology_Incremental_20261018",
    "early_topology_adjusted": "inputs/STAMP_Topology_Confounding_20261018",
    "seed": 20260923,
    "n_outer_folds": 5,
    "n_outer_repeats": 5,
    "n_inner_folds": 5,
    "inner_seed_step": 1000,
    "final_inner_seed": 20269923,
    "cell_threshold_percentile": 95,
    "cell_C": 0.3,
    "patient_C": 1.0,
    "clinical_threshold": 0.6,
    "auc_bootstrap": 5000,
}

ROOT = Path(__file__).resolve().parents[1]
_config_env = os.environ.get("STAMP_CONFIG")
CONFIG = Path(_config_env).resolve() if _config_env else None
SETTINGS = DEFAULT_SETTINGS.copy()
if CONFIG is not None:
    SETTINGS.update(json.loads(CONFIG.read_text(encoding="utf-8-sig")))
RUN = Path(os.environ.get("STAMP_RUN_DIR", ROOT / "run")).resolve()
SEED = SETTINGS["seed"]


def input_path(name):
    path = Path(SETTINGS[name])
    anchor = CONFIG.parent if CONFIG is not None else ROOT
    return path if path.is_absolute() else anchor / path


def archived(member):
    with ZipFile(input_path('archive')) as z:
        return z.read(f'Reproducibility/{member}')


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    scratch = path.with_suffix(path.suffix + '.partial')
    scratch.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    scratch.replace(path)


# Frozen features and patient summaries

FEATURES = [
    "dapi_geometry_area_frac",
    "dapi_geometry_circularity",
    "dapi_intensity_cv",
    "dapi_intensity_entropy",
    "dapi_H1_Mean_P001",
    "k17_intensity_mean",
    "k17_geometry_obj_px",
    "k17_geometry_circularity",
    "k17_texture_glcm_correlation",
    "k17_H0_Raw_Count_P001",
    "TopoV2_Q70_HoleAreaPeripheralFraction",
    "Legacy_H0_Mean_P005",
    "dapi_H1_Raw_Count_P001",
    "dapi_H0_Raw_Count_P001",
    "dapi_Beta1_AUC_I020",
    "Texture_GLCM_Energy_d1",
    "TopoV2_EulerDensity_Mean",
    "TopoV2_H1AreaShare",
    "k17_texture_local_std",
    "k17_geometry_eccentricity",
]


DAPI_FEATURES = [f for f in FEATURES if f.startswith("dapi_")]


K17_FEATURES = [f for f in FEATURES if not f.startswith("dapi_")]


TOPOLOGY_FEATURES = [
    "dapi_H1_Mean_P001",
    "dapi_H1_Raw_Count_P001",
    "dapi_H0_Raw_Count_P001",
    "dapi_Beta1_AUC_I020",
    "k17_H0_Raw_Count_P001",
    "Legacy_H0_Mean_P005",
    "TopoV2_EulerDensity_Mean",
    "TopoV2_H1AreaShare",
    "TopoV2_Q70_HoleAreaPeripheralFraction",
]


NON_TOPOLOGY_FEATURES = [f for f in FEATURES if f not in TOPOLOGY_FEATURES]


INTEGER_FEATURES = [
    "k17_geometry_obj_px",
    "k17_H0_Raw_Count_P001",
    "dapi_H1_Raw_Count_P001",
    "dapi_H0_Raw_Count_P001",
]


PATIENT_SUMMARIES = [
    "s_mean",
    "s_top5",
    "s_bot5",
    "s_top10pct",
    "s_bot10pct",
    "s_sd",
    "n_cells",
    "n_atyp",
    "frac_atyp",
    "at_least_5_atypical",
]


assert len(FEATURES) == 20


assert len(DAPI_FEATURES) == 8


assert len(K17_FEATURES) == 12


assert len(TOPOLOGY_FEATURES) == 9


assert len(NON_TOPOLOGY_FEATURES) == 11


# Paper cohort and archive input/output

ROLES = ('development', 'evaluation')


EXPECTED = {'development': (301, 160, 6703, 3956), 'evaluation': (75, 40, 1896, 1209)}


META = ['pid', 'cell_id', 'label', 'dapi_available']


def patient_sort_key(value):
    text = str(value)
    match = re.fullmatch(r"[A-Za-z][A-Za-z0-9]*P([0-9]{4})", text)
    if match:
        return (0, int(match[1]))
    if text.isdecimal():
        return (0, int(text))
    return (1, text)


# The two feature and split paths use the directory names stored in the approved archive.


def manifest():
    """Validate workbook membership against the fixed 301/75 patient split."""
    from sklearn.model_selection import train_test_split

    columns = ['patient_id', 'true_label', 'n_cells', 'dapi_available_cells']
    archive = pd.read_csv(BytesIO(archived('sim_source/data/split_manifest.csv')),
                          usecols=columns, dtype={'patient_id': str})
    archive = archive.set_index('patient_id', verify_integrity=True).sort_index()
    split_config = json.loads((ROOT / 'verification/cohort_split/split_config.json').read_text(encoding='utf-8'))
    parameters = split_config['outer_cohort_split']
    memberships = train_test_split(
        archive.index, test_size=parameters['evaluation_size'],
        stratify=archive.true_label, random_state=parameters['random_state'],
    )
    file = input_path('workbook')
    from openpyxl import load_workbook

    workbook = load_workbook(file, read_only=True, data_only=True)
    result = {}
    try:
        for page, role, members in zip(workbook, ROLES, memberships, strict=True):
            rows = [row for row in list(page.values)[1:] if row[1]]
            cols = ['clinical_id','pid','label','paired'][:len(rows[0])]
            frame = pd.DataFrame(rows, columns=cols).set_index('pid').sort_index()
            frame['clinical_id'] = pd.to_numeric(frame.clinical_id, errors='raise').astype(int)
            if not frame.index.is_unique or not frame.clinical_id.is_unique:
                raise ValueError(f'Duplicate patient in {role}')
            expected = archive.loc[members].sort_index()
            if not frame.index.equals(expected.index):
                raise ValueError(f'Workbook membership differs from the fixed {role} split')
            pd.testing.assert_series_equal(frame.label, expected.true_label, check_names=False, check_index_type=False)
            frame = frame.join(expected[['n_cells','dapi_available_cells']], validate='one_to_one')
            expected_totals = EXPECTED[role]
            actual = (len(frame), int(frame.label.sum()), int(frame.n_cells.sum()), int(frame.dapi_available_cells.sum()))
            if actual!=expected_totals:
                raise ValueError(f'Unexpected {role} totals: {actual}')
            result[role]=frame
    finally:
        workbook.close()
    dev, ev = result.values()
    if set(dev.index)&set(ev.index) or set(dev.clinical_id)&set(ev.clinical_id):
        raise ValueError('Development and evaluation overlap')
    paired = paired_ids(ev)
    if len(paired)!=59 or ev.loc[list(paired),'label'].sum()!=36:
        raise ValueError('Unexpected paired cohort')
    # Check the paired identities when the archive also includes the paired results.
    try:
        paired_results = archived('results/ridge_301_75/ridge_paired.csv')
    except KeyError:
        return result
    expected_pairs = pd.read_csv(BytesIO(paired_results)).set_index('pid', verify_integrity=True)
    if set(expected_pairs.index) != paired:
        raise ValueError('Workbook and archived paired identities differ')
    pd.testing.assert_series_equal(ev.loc[expected_pairs.index, 'label'], expected_pairs.label, check_names=False)
    return result


def paired_ids(evaluation):
    flag = evaluation.paired
    absent = flag.isna() | flag.astype(str).str.strip().isin(['','否','0','False'])
    return set(flag.index[~absent])


def validate_cells(cells, patients, check_labels=True):
    if cells.cell_id.duplicated().any():
        raise ValueError('Duplicate cell identifiers')
    counts = cells.groupby('pid').size().sort_index()
    pd.testing.assert_series_equal(counts, patients.n_cells.sort_index(), check_names=False)
    present = cells.groupby('pid').dapi_available.sum().sort_index()
    pd.testing.assert_series_equal(present, patients.dapi_available_cells.sort_index(), check_names=False)
    if check_labels:
        np.testing.assert_array_equal(cells.label, cells.pid.map(patients.label))
    if cells[FEATURES].isna().all(axis=1).any():
        raise ValueError('A cell has all 20 descriptors missing')


def archived_cells():
    cells = pd.read_csv(BytesIO(archived('sim_source/data/cell_features_20.csv.gz')),compression='gzip',low_memory=False)
    # Only the archived cell identities, features and labels are needed here.
    # The 301/75 analysis role is supplied exclusively by the verified workbook.
    cells = cells.rename(columns=dict(zip(['AnonPatientID','AnonCellID','TrueLabel','DAPI_Available'],META)))
    return cells[META+FEATURES]


def load_paper_csv_data(feature_path, manifest_path):
    roster = pd.read_csv(manifest_path, dtype={'pid': str}).set_index('pid', verify_integrity=True)
    cells = pd.read_csv(feature_path, dtype={'pid': str, 'cell_id': str}, low_memory=False)
    if set(roster.split) != set(ROLES) or not roster.label.isin([0, 1]).all():
        raise ValueError('The manifest must contain the two paper cohorts and binary UC labels')
    if set(cells.pid) != set(roster.index) or not cells.split.eq(cells.pid.map(roster.split)).all():
        raise ValueError('Feature assignments differ from the patient manifest')
    if cells.cell_id.isna().any() or cells.cell_id.duplicated().any():
        raise ValueError('Cell identifiers are missing or duplicated')
    if not cells.dapi_available.isin([0, 1]).all():
        raise ValueError('DAPI availability must be 0 or 1 for each cell')

    counts = cells.groupby('pid').dapi_available.agg(n_cells='size', dapi_available_cells='sum')
    roster = roster.join(counts, validate='one_to_one')
    cohorts = {role: roster[roster.split.eq(role)].sort_index() for role in ROLES}
    for role, cohort in cohorts.items():
        observed = (len(cohort), int(cohort.label.sum()), int(cohort.n_cells.sum()),
                    int(cohort.dapi_available_cells.sum()))
        if observed != EXPECTED[role]:
            raise ValueError(f'Unexpected {role} totals: {observed}')
    return cohorts, cells[META+FEATURES], {'split_manifest_sha256': checksum(manifest_path)}


def features_path(role):
    if role not in ROLES:
        raise ValueError(f'Unknown 301/75 role: {role}')
    return RUN / f'{role}_features.csv.gz'


def cohort_path(role):
    if role not in ROLES:
        raise ValueError(f'Unknown 301/75 role: {role}')
    return RUN / f'{role}_cohort.csv'


def load_cohort(role):
    columns = ['pid', 'label', 'n_cells', 'dapi_available_cells']
    return pd.read_csv(cohort_path(role),usecols=columns).set_index('pid',verify_integrity=True)


def load_cells(role=None, with_labels=True):
    columns = META+FEATURES if with_labels else [c for c in META+FEATURES if c!='label']
    if role is None:
        return pd.concat([load_cells(r,with_labels=with_labels) for r in ROLES],ignore_index=True)
    data = pd.read_csv(features_path(role),usecols=columns,low_memory=False)
    data[FEATURES] = data[FEATURES].apply(pd.to_numeric,errors='raise').replace([np.inf,-np.inf],np.nan)
    return data[columns]


def label_map(cells):
    labels = cells.groupby('pid',sort=False).label
    if not labels.nunique().eq(1).all():
        raise ValueError('Conflicting labels for a patient')
    return labels.first().astype(int).to_dict()


def extraction_metadata():
    return json.loads((RUN/'extraction.json').read_text(encoding='utf-8'))


def cohort_provenance(metadata):
    hashes = {key: metadata[key] for key in ('workbook_sha256', 'split_manifest_sha256') if key in metadata}
    if len(hashes) != 1:
        raise ValueError('Expected one cohort source fingerprint from the workbook or bundled manifest')
    return hashes


def workbook_sha():
    return sha256(input_path('workbook').read_bytes()).hexdigest()


def checksum(path):
    return sha256(path.read_bytes()).hexdigest()


# TIFF image matching, masks and feature calculations

CELL_KEY_RE = re.compile(
    r"^(\d+)-(\d+)-(\d+).*?_3_(\d+)\.(?:tif|tiff)$", re.IGNORECASE
)


PH_RES = 512


MIN_OBJ = 200


TOPO_LEVELS = np.round(np.arange(5, 100, 5) / 100.0, 2)


TOPO_DENSITY_SCALE = 10000.0


EPS = 1e-12


def cell_key(filename):
    match = CELL_KEY_RE.match(Path(filename).name)
    return tuple(int(v) for v in match.groups()) if match else None


def list_tiffs(path):
    path = Path(path)
    if path.is_file():
        if path.suffix.lower() not in {".tif", ".tiff"}:
            raise ValueError("Input must be a TIFF: %s" % path)
        return [path.resolve()]
    if not path.is_dir():
        raise ValueError("Input does not exist: %s" % path)
    # Recursively include every available single-cell crop under a patient folder.
    result = sorted(
        (p.resolve() for p in path.rglob("*")
         if p.is_file() and p.suffix.lower() in {".tif", ".tiff"}),
        key=lambda p: str(p).lower(),
    )
    if not result:
        raise ValueError("No TIFF files found in %s" % path)
    return result


def mask_path(image_path):
    candidate = Path(image_path).with_suffix(".png")
    return str(candidate) if candidate.is_file() else ""


def build_dapi_index(folder):
    key_index = {}
    name_index = {}
    duplicates = {}
    duplicate_names = {}
    for path in list_tiffs(folder):
        lowered = path.name.lower()
        if lowered in name_index:
            duplicate_names.setdefault(lowered, [str(name_index[lowered])]).append(str(path))
        else:
            name_index[lowered] = path
        key = cell_key(path.name)
        if key is None:
            continue
        if key in key_index:
            duplicates.setdefault(key, [str(key_index[key])]).append(str(path))
        else:
            key_index[key] = path
    if duplicate_names:
        name, paths = next(iter(duplicate_names.items()))
        raise ValueError("Non-unique DAPI filename %s: %s" % (name, paths))
    if duplicates:
        key, names = next(iter(duplicates.items()))
        raise ValueError("Non-unique DAPI cell key %s: %s" % (key, names))
    return name_index, key_index


def build_manifest(k17_input, dapi_input=None, patient_id=None):
    k17_paths = list_tiffs(k17_input)
    input_is_directory = Path(k17_input).is_dir()
    # For a directory, --patient-id means "select every image belonging to this
    # patient", not "rename all images in this directory as one patient".
    if input_is_directory and patient_id is not None:
        parsed = [(path, cell_key(path.name)) for path in k17_paths]
        parseable = [(path, key) for path, key in parsed if key is not None]
        if parseable:
            k17_paths = [path for path, key in parseable if key[0] == int(patient_id)]
            if not k17_paths:
                raise ValueError("No K17 TIFF belongs to patient %s" % patient_id)
    dapi_input = Path(dapi_input).resolve() if dapi_input else None
    if dapi_input is not None and not dapi_input.exists():
        raise ValueError("DAPI input does not exist: %s" % dapi_input)
    if dapi_input is not None and dapi_input.is_file() and len(k17_paths) != 1:
        raise ValueError("A single DAPI file requires a single K17 file")
    dapi_one = dapi_input if dapi_input is not None and dapi_input.is_file() else None
    dapi_dir = dapi_input if dapi_input is not None and dapi_input.is_dir() else None
    if dapi_dir:
        dapi_name_index, dapi_key_index = build_dapi_index(dapi_dir)
    else:
        dapi_name_index, dapi_key_index = {}, {}

    rows = []
    for i, k17_path in enumerate(k17_paths, 1):
        key = cell_key(k17_path.name)
        if key is None:
            if patient_id is None:
                raise ValueError("Cannot parse patient ID; use --patient-id: %s" % k17_path.name)
            pid, slide, field, roi = int(patient_id), 0, 0, i
        else:
            parsed_pid, slide, field, roi = key
            pid = int(patient_id) if (patient_id is not None and not input_is_directory) else parsed_pid

        dapi_path = None
        match_mode = "missing"
        if dapi_one is not None:
            dapi_path, match_mode = dapi_one, "explicit_single"
        elif dapi_dir is not None:
            exact = dapi_name_index.get(k17_path.name.lower())
            if exact is not None:
                dapi_path, match_mode = exact, "exact_filename_recursive"
            elif key is not None and key in dapi_key_index:
                dapi_path, match_mode = dapi_key_index[key], "canonical_unique"
        rows.append({
            "File": k17_path.name,
            "pid": int(pid), "slide": int(slide), "field": int(field), "roi": int(roi),
            "k17_path": str(k17_path),
            "dapi_path": str(dapi_path) if dapi_path is not None else "",
            "k17_mask_path": mask_path(k17_path),
            "dapi_mask_path": mask_path(dapi_path) if dapi_path is not None else "",
            "dapi_match_mode": match_mode,
        })
    return pd.DataFrame(rows)


def read_gray(path):
    import tifffile

    image = np.asarray(tifffile.imread(path))
    if image.ndim == 3:
        values = image.reshape(-1, image.shape[-1]).astype(np.float64)
        image = image[..., int(np.argmax(values.var(0)))] if image.shape[-1] in (3, 4) else image[0]
    image = np.squeeze(image).astype(np.float32)
    if image.ndim != 2 or not np.all(np.isfinite(image)):
        raise ValueError("Expected a finite 2-D image, got %s" % (image.shape,))
    return image


def norm01(image):
    p1, p995 = np.percentile(image, 1.0), np.percentile(image, 99.5)
    if not np.isfinite(p1) or p995 <= p1:
        return np.zeros_like(image, np.float32)
    return np.clip((image - p1) / (p995 - p1), 0, 1).astype(np.float32)


def read_png_mask(path, reference):
    if not path:
        return None
    try:
        from PIL import Image
        mask = np.array(Image.open(path).convert("L"))
    except Exception:
        return None
    mask = np.squeeze(mask)
    if mask.shape != reference.shape:
        return None
    binary = mask > 127
    fraction = binary.mean()
    return binary if 0.02 <= fraction <= 0.98 else None


def base_foreground(image, png_mask):
    from scipy import ndimage as ndi
    from scipy.ndimage import binary_fill_holes
    from skimage.filters import threshold_otsu
    from skimage.morphology import remove_small_objects

    if png_mask is not None:
        return png_mask
    if image.max() <= image.min():
        return np.zeros(image.shape, bool)
    lab, nlab = ndi.label(image > 0, structure=np.ones((3, 3)))
    if nlab > 0:
        counts = np.bincount(lab.ravel().astype(int))
        counts[0] = 0
        candidate = binary_fill_holes(lab == int(counts.argmax()))
        if candidate.sum() >= 50:
            return candidate
    try:
        cutoff = threshold_otsu(image)
    except Exception:
        cutoff = 0.5 * float(image.max())
    return remove_small_objects(image > cutoff, min_size=MIN_OBJ)


def base_features(image, mask, prefix):
    from scipy import ndimage as ndi
    from skimage.feature import graycomatrix
    from skimage.feature import graycoprops
    from skimage.measure import perimeter
    from skimage.measure import regionprops

    result = {}
    n = int(mask.sum())
    if n < 10:
        raise ValueError("Foreground mask is too small")
    lab, _ = ndi.label(mask, structure=np.ones((3, 3)))
    props = regionprops(lab, intensity_image=image)
    area = float(n)
    h, w = image.shape
    per = float(perimeter(mask))
    prop = max(props, key=lambda item: item.area)
    eigen = prop.inertia_tensor_eigvals
    eccentricity = 0.0
    try:
        if len(eigen) == 2 and eigen[0] > 0:
            eccentricity = float(np.sqrt(1 - eigen[1] / eigen[0]))
    except Exception:
        pass
    values = image[mask].astype(np.float64)
    mean = float(values.mean())
    sd = float(values.std())
    histogram, _ = np.histogram(values, bins=256, range=(0, 1))
    probability = histogram / histogram.sum()
    nonzero = probability[probability > 0]
    entropy = float(-(nonzero * np.log2(nonzero)).sum())
    quantized = (image * 15).astype(np.uint8)
    glcm = graycomatrix(
        quantized, distances=[1], angles=[0, np.pi/4, np.pi/2, 3*np.pi/4],
        levels=16, symmetric=True, normed=True,
    )
    correlation = float(graycoprops(glcm, "correlation").mean())
    local_std = float(ndi.uniform_filter(image.astype(np.float32), 7)[mask].std())

    result[prefix + "geometry_area_frac"] = area / (h * w)
    result[prefix + "geometry_obj_px"] = area
    result[prefix + "geometry_circularity"] = 4 * np.pi * area / (per ** 2) if per > 0 else 0.0
    result[prefix + "geometry_eccentricity"] = eccentricity
    result[prefix + "intensity_mean"] = mean
    result[prefix + "intensity_cv"] = sd / (mean + 1e-9)
    result[prefix + "intensity_entropy"] = entropy
    result[prefix + "texture_glcm_correlation"] = correlation
    result[prefix + "texture_local_std"] = local_std
    return result


def topology_image(normalized):
    from scipy.ndimage import gaussian_filter
    from skimage.filters import threshold_otsu
    from skimage.morphology import remove_small_objects
    from skimage.transform import resize

    image = resize(
        normalized, (PH_RES, PH_RES), order=1, mode="reflect",
        anti_aliasing=True, preserve_range=True,
    ).astype(np.float32)
    image = np.clip(gaussian_filter(image, 1.0), 0, 1)
    try:
        mask = image > threshold_otsu(image)
    except Exception:
        mask = image > 0.5
    mask = remove_small_objects(mask, min_size=MIN_OBJ)
    return image, mask


def cubical_intervals(image):
    import gudhi as gd

    complex_ = gd.CubicalComplex(top_dimensional_cells=(1.0 - image).astype(np.float64))
    complex_.persistence(homology_coeff_field=2, min_persistence=0.0)
    h0 = np.asarray(complex_.persistence_intervals_in_dimension(0), float).reshape(-1, 2)
    h1 = np.asarray(complex_.persistence_intervals_in_dimension(1), float).reshape(-1, 2)
    return h0, h1


def finite_lifetimes(intervals):
    if len(intervals) == 0:
        return np.empty(0, dtype=float)
    finite = intervals[np.isfinite(intervals[:, 1])]
    life = finite[:, 1] - finite[:, 0]
    return life[np.isfinite(life)]


def part_a_topology_features(image, prefix):
    h0, h1 = cubical_intervals(image)
    result = {
        prefix + "H0_Raw_Count_P001": float(len(h0)),
        prefix + "H1_Raw_Count_P001": float(len(h1)),
    }
    h1_life = finite_lifetimes(h1)
    selected = h1_life[h1_life >= 0.001]
    result[prefix + "H1_Mean_P001"] = float(selected.mean()) if len(selected) else 0.0

    thresholds = np.linspace(0, 1, 201)
    beta1 = np.zeros(len(thresholds), dtype=float)
    if len(h1):
        birth, death = h1[:, 0], h1[:, 1]
        for i, threshold in enumerate(thresholds):
            beta1[i] = np.sum((birth <= threshold) & (death > threshold))
    keep = thresholds >= 0.20
    result[prefix + "Beta1_AUC_I020"] = float(np.trapezoid(beta1[keep], thresholds[keep]))
    return result


def legacy_h0_mean_p005(image):
    h0, _ = cubical_intervals(image)
    if len(h0) == 0:
        return 0.0
    h0 = h0.copy()
    h0[np.isinf(h0[:, 1]), 1] = 1.0
    life = h0[:, 1] - h0[:, 0]
    life = life[np.isfinite(life)]
    selected = life[life >= 0.05]
    return float(selected.mean()) if len(selected) else 0.0


def frozen_mask_and_rank(raw_image):
    from scipy.ndimage import binary_fill_holes
    from scipy.stats import rankdata
    from skimage.measure import label

    image = np.asarray(raw_image, dtype=np.float64)
    if image.ndim != 2 or not np.all(np.isfinite(image)) or np.max(image) <= 0:
        raise ValueError("Invalid image for frozen mask/rank")
    lab = label(image > 0, connectivity=2)
    if lab.max() == 0:
        raise ValueError("No cell detected")
    counts = np.bincount(lab.ravel())
    counts[0] = 0
    mask = binary_fill_holes(lab == np.argmax(counts))
    if mask.sum() < 50:
        raise ValueError("Cell mask too small")
    values = image[mask]
    if np.ptp(values) == 0:
        raise ValueError("No intensity variation")
    ranks = (rankdata(values, method="average") - 1) / max(len(values) - 1, 1)
    rank_image = np.zeros_like(image, dtype=np.float64)
    rank_image[mask] = ranks
    return mask, rank_image


def filtered_betti(binary):
    from skimage.measure import euler_number
    from skimage.measure import label

    beta0 = int(label(binary, connectivity=2).max())
    chi = int(euler_number(binary, connectivity=2))
    return beta0, beta0 - chi, chi


def topov2_required(mask, rank_image):
    from scipy.ndimage import binary_fill_holes
    from scipy.ndimage import distance_transform_edt
    from skimage.measure import label

    area = int(mask.sum())
    beta0_curve, beta1_curve, euler_curve = [], [], []
    hole_q70 = None
    for q in TOPO_LEVELS:
        binary = mask & (rank_image >= q)
        beta0, beta1, chi = filtered_betti(binary)
        beta0_curve.append(beta0 * TOPO_DENSITY_SCALE / area)
        beta1_curve.append(beta1 * TOPO_DENSITY_SCALE / area)
        euler_curve.append(chi * TOPO_DENSITY_SCALE / area)
        if q == 0.70:
            hole_q70 = binary_fill_holes(binary) & ~binary & mask
            hole_count = int(label(hole_q70, connectivity=1).max())
            if hole_count != beta1:
                raise ValueError("Q70 hole/Euler mismatch: %d vs %d" % (hole_count, beta1))

    depth = distance_transform_edt(mask)
    depth_norm = depth / max(float(depth.max()), EPS)
    if hole_q70 is not None and hole_q70.any():
        peripheral = float(np.mean(depth_norm[hole_q70] <= (1 / 3)))
    else:
        peripheral = np.nan
    beta0_curve = np.asarray(beta0_curve, float)
    beta1_curve = np.asarray(beta1_curve, float)
    euler_curve = np.asarray(euler_curve, float)
    area0 = float(np.trapezoid(beta0_curve, TOPO_LEVELS))
    area1 = float(np.trapezoid(beta1_curve, TOPO_LEVELS))
    return {
        "TopoV2_Q70_HoleAreaPeripheralFraction": peripheral,
        "TopoV2_EulerDensity_Mean": float(euler_curve.mean()),
        "TopoV2_H1AreaShare": area1 / (area0 + area1) if area0 + area1 > 0 else np.nan,
    }


def cooccurrence_d1(mask, quantized):
    levels = 16
    offsets = ((0, 1), (1, 0), (1, 1), (1, -1))
    h, w = mask.shape
    matrix = np.zeros((levels, levels), dtype=np.float64)
    pairs = 0
    for dy, dx in offsets:
        y0, y1 = max(0, -dy), h - max(0, dy)
        x0, x1 = max(0, -dx), w - max(0, dx)
        m0 = mask[y0:y1, x0:x1]
        m1 = mask[y0 + dy:y1 + dy, x0 + dx:x1 + dx]
        valid = m0 & m1
        if not valid.any():
            continue
        a = quantized[y0:y1, x0:x1][valid].astype(np.int16)
        b = quantized[y0 + dy:y1 + dy, x0 + dx:x1 + dx][valid].astype(np.int16)
        histogram = np.bincount(a * levels + b, minlength=levels ** 2).reshape(levels, levels)
        matrix += histogram + histogram.T
        pairs += len(a)
    if pairs:
        matrix /= matrix.sum()
    return matrix


def texture_glcm_energy_d1(mask, rank_image):
    quantized = np.minimum((rank_image * 16).astype(np.uint8), 15)
    matrix = cooccurrence_d1(mask, quantized)
    return float(math.sqrt(np.sum(matrix * matrix))) if matrix.sum() > 0 else np.nan


def extract_channel(path, png_mask_path, prefix):
    raw = read_gray(path)
    normalized = norm01(raw)
    png_mask = read_png_mask(png_mask_path, raw)
    foreground = base_foreground(normalized, png_mask)
    result = base_features(normalized, foreground, prefix)
    topo_image, _ = topology_image(normalized)
    result.update(part_a_topology_features(topo_image, prefix))
    return raw, topo_image, result


def extract_one(record):
    output = {
        "File": record["File"], "pid": int(record["pid"]),
        "slide": int(record["slide"]), "field": int(record["field"]),
        "roi": int(record["roi"]), "dapi_match_mode": record["dapi_match_mode"],
    }
    raw_k17, k17_topology, k17_features = extract_channel(
        record["k17_path"], record["k17_mask_path"], "k17_"
    )
    output.update(k17_features)
    frozen_mask, frozen_rank = frozen_mask_and_rank(raw_k17)
    output.update(topov2_required(frozen_mask, frozen_rank))
    output["Legacy_H0_Mean_P005"] = legacy_h0_mean_p005(k17_topology)
    output["Texture_GLCM_Energy_d1"] = texture_glcm_energy_d1(frozen_mask, frozen_rank)
    output["k17_present"] = 1

    dapi_path = record.get("dapi_path", "")
    if dapi_path and Path(dapi_path).is_file():
        _, _, dapi_features = extract_channel(
            dapi_path, record.get("dapi_mask_path", ""), "dapi_"
        )
        output.update(dapi_features)
        output["dapi_present"] = 1
    else:
        output["dapi_present"] = 0
        for name in FEATURES:
            if name.startswith("dapi_"):
                output[name] = np.nan

    missing = [name for name in FEATURES if name not in output]
    if missing:
        raise ValueError("Internal extraction omitted: %s" % missing)
    return output


# Paper cohort extraction

def raw_manifest(partitions):
    patients = pd.concat(partitions.values())
    images = build_manifest(input_path('k17'), input_path('dapi'))
    images = images[images.pid.isin(patients.clinical_id)].copy()
    missing = set(patients.clinical_id)-set(images.pid)
    if missing:
        raise ValueError(f'No K17 TIFFs for {len(missing)} verified patients. Feature extraction stopped.')
    crosswalk = patients.reset_index().set_index('clinical_id')
    images['anon'] = images.pid.map(crosswalk.pid)
    images['label'] = images.pid.map(crosswalk.label)
    images['cell_id'] = images.anon+'-'+images.slide.astype(str)+'-'+images.field.astype(str)+'-'+images.roi.astype(str)
    if images.cell_id.duplicated().any():
        raise ValueError('Duplicate K17 cell keys in the supervised cohort')
    for role, frame in partitions.items():
        subset = images[images.anon.isin(frame.index)]
        pd.testing.assert_series_equal(subset.groupby('anon').size().sort_index(),frame.n_cells.sort_index(),check_names=False)
        dapi = subset.dapi_path.ne('').groupby(subset.anon).sum().sort_index()
        pd.testing.assert_series_equal(dapi,frame.dapi_available_cells.sort_index(),check_names=False)
        print(f'{role}: {len(frame)} patients, {len(subset)} K17, {int(dapi.sum())} paired DAPI',flush=True)
    print(f'Masks alongside images: K17={images.k17_mask_path.ne("").sum()}, DAPI={images.dapi_mask_path.ne("").sum()}',flush=True)
    return images


def run_cell(record):
    try:
        extracted = extract_one(record)
    except (OSError, ValueError) as error:
        raise RuntimeError(f'Cannot extract frozen descriptors for cell {record["cell_id"]}') from error
    return {'pid':record['anon'],'cell_id':record['cell_id'],'label':record['label'],
            'dapi_available':extracted['dapi_present'],**{f:extracted[f] for f in FEATURES}}


def extract(images, workers):
    items = images.to_dict('records')
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for index, row in enumerate(pool.map(run_cell,items,chunksize=4),1):
            rows.append(row)
            if index%100==0 or index==len(items):
                print(f'Extracted {index}/{len(items)} cells',flush=True)
    return pd.DataFrame(rows,columns=META+FEATURES)


def read_feature_table(path):
    """Read a CSV/CSV.GZ with one row per cell and a patient ID per row."""
    cells = pd.read_csv(path, dtype={"pid": str, "patient_id": str, "cell_id": str},
                        keep_default_na=False, low_memory=False)
    if "pid" not in cells and "patient_id" in cells:
        cells = cells.rename(columns={"patient_id": "pid"})
    missing = [column for column in ["pid", *FEATURES] if column not in cells]
    if missing:
        raise ValueError("Missing feature table columns: " + ", ".join(missing))
    if cells.empty or cells["pid"].str.strip().eq("").any():
        raise ValueError("Provide at least one cell and a nonempty patient ID for each row.")
    cells["pid"] = cells["pid"].str.strip()
    if "cell_id" in cells and cells[["pid", "cell_id"]].duplicated().any():
        raise ValueError("Each cell_id must be unique within its patient.")
    feature_values = cells[FEATURES].astype("string")
    missing_values = feature_values.apply(lambda column: column.str.fullmatch(r"^\s*(?:NA|NaN|N/A)?\s*$"))
    cells[FEATURES] = feature_values.mask(missing_values).apply(pd.to_numeric, errors="raise").astype(float)
    if np.isinf(cells[FEATURES].to_numpy(dtype=float)).any():
        raise ValueError("Infinite feature values are unsupported. Use blank fields for missing values.")
    if cells[FEATURES].isna().all(axis=1).any():
        raise ValueError("Each row needs at least one measured feature.")
    return cells


def validate_binary_labels(cells):
    if "label" not in cells:
        raise ValueError("Add a label column with one binary patient label (0 or 1) per cell row.")
    labels = pd.to_numeric(cells["label"], errors="coerce")
    if not labels.isin([0, 1]).all():
        raise ValueError("Labels must be 0 or 1 on every row.")
    cells["label"] = labels.astype(int)
    return label_map(cells)


def extract_single(args):
    paths = [args.k17, args.dapi, args.k17_mask, args.dapi_mask]
    for path in paths:
        if path is not None and not path.is_file():
            raise FileNotFoundError(path)
    if args.dapi_mask is not None and args.dapi is None:
        raise ValueError("--dapi-mask requires --dapi.")
    if not args.patient_id.strip() or args.cell_id is not None and not args.cell_id.strip():
        raise ValueError("Patient and cell IDs must be nonempty.")
    record = {
        "File": args.k17.name, "pid": 0, "slide": 0, "field": 0, "roi": 0,
        "k17_path": str(args.k17), "k17_mask_path": str(args.k17_mask or ""),
        "dapi_path": str(args.dapi or ""), "dapi_mask_path": str(args.dapi_mask or ""),
        "dapi_match_mode": "explicit" if args.dapi else "none",
    }
    result = extract_one(record)
    row = {"pid": args.patient_id, "cell_id": args.cell_id or args.k17.stem,
           "dapi_available": result["dapi_present"]}
    if args.label is not None:
        row["label"] = args.label
    row.update({name: result[name] for name in FEATURES})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([row]).to_csv(args.output, index=False)
    print(f"Wrote 20 feature columns for one cell to {args.output}")


def extract_paper(args):
    if args.from_csv:
        partitions, cells, provenance = load_paper_csv_data(args.feature_table, args.split_manifest)
        origin = "controlled-access paper feature and split CSVs"
    else:
        for key, source in (("workbook", args.workbook), ("archive", args.archive),
                            ("k17", args.k17_dir), ("dapi", args.dapi_dir)):
            if source is not None:
                SETTINGS[key] = str(source.resolve())
        partitions = manifest()
        print("Verified outcomes and identities for 301 development, 75 evaluation, 59 paired patients.", flush=True)
        if args.manifest_only:
            RUN.mkdir(parents=True, exist_ok=True)
            raw_manifest(partitions)
            return
        provenance = {"workbook_sha256": workbook_sha()}
        if args.from_archive:
            cells = archived_cells()
            origin = "archived cell_features_20.csv.gz"
        else:
            cells = extract(raw_manifest(partitions), args.workers)
            origin = "TIFF crops and masks"
    if set(cells.pid) != set().union(*(set(p.index) for p in partitions.values())):
        raise ValueError("Extracted cells and verified cohort contain different patients")
    RUN.mkdir(parents=True, exist_ok=True)
    digests = {}
    for role, frame in partitions.items():
        data = cells[cells.pid.isin(frame.index)].copy()
        validate_cells(data, frame)
        path = features_path(role)
        temp = path.with_suffix(".partial")
        data.to_csv(temp, index=False, compression={"method": "gzip", "mtime": 0})
        temp.replace(path)
        cohort = cohort_path(role)
        temp = cohort.with_suffix(".partial")
        frame[["label", "n_cells", "dapi_available_cells"]].to_csv(temp)
        temp.replace(cohort)
        digests[role] = {"features": checksum(path), "cohort": checksum(cohort)}
    write_json(RUN / "extraction.json", {"origin": origin, **provenance,
                                       "totals": EXPECTED, "sha256": digests})
    print(f"{origin}: 8,599 cells passed the 301/75 integrity checks.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--k17", type=Path, help="K17 TIFF of one segmented cell")
    mode.add_argument("--from-csv", action="store_true", help="Prepare the fixed paper split from controlled-access CSVs")
    mode.add_argument("--from-archive", action="store_true", help="Replay the paper from archived features")
    mode.add_argument("--paper-images", action="store_true", help="Extract the whole paper cohort from TIFFs")
    mode.add_argument("--manifest-only", action="store_true", help="Check the paper TIFF inventory")
    image = parser.add_argument_group("Single-cell TIFF options")
    image.add_argument("--dapi", type=Path, help="Corresponding DAPI TIFF, if available")
    image.add_argument("--k17-mask", type=Path, help="Optional K17 PNG mask")
    image.add_argument("--dapi-mask", type=Path, help="Optional DAPI PNG mask")
    image.add_argument("--patient-id", default="patient_001")
    image.add_argument("--cell-id", help="Default: the K17 TIFF filename stem")
    image.add_argument("--label", type=int, choices=(0, 1))
    image.add_argument("--output", type=Path, default=Path("cell_features.csv"))
    paper = parser.add_argument_group("Paper cohort options")
    paper.add_argument("--workbook", type=Path, help="Verified 301/75 roster workbook")
    paper.add_argument("--archive", type=Path, help="Paper reproducibility archive")
    paper.add_argument("--feature-table", type=Path, help="Controlled-access cell feature CSV")
    paper.add_argument("--split-manifest", type=Path, help="Controlled-access fixed patient split CSV")
    paper.add_argument("--k17-dir", type=Path, help="Paper K17 directory")
    paper.add_argument("--dapi-dir", type=Path, help="Paper DAPI directory")
    paper.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.from_csv and not (args.feature_table and args.split_manifest):
        parser.error("--from-csv requires --feature-table and --split-manifest")
    if any((args.feature_table, args.split_manifest)) and not args.from_csv:
        parser.error("--feature-table and --split-manifest require --from-csv")
    if args.from_csv and any((args.workbook, args.archive, args.k17_dir, args.dapi_dir)):
        parser.error("CSV replay takes a feature table and a split manifest")
    try:
        if args.k17 is not None:
            extract_single(args)
        else:
            extract_paper(args)
    except (ValueError, OSError, ImportError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
