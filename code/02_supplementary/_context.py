"""Locate the common configuration and result directories."""
from importlib import import_module
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'01_main'))


extract_code = import_module("01_extract")
train_code = import_module("02_train")

DAPI_FEATURES = extract_code.DAPI_FEATURES
FEATURES = extract_code.FEATURES
K17_FEATURES = extract_code.K17_FEATURES
PATIENT_SUMMARIES = extract_code.PATIENT_SUMMARIES
RUN = extract_code.RUN
SEED = extract_code.SEED
SETTINGS = extract_code.SETTINGS
TOPOLOGY_FEATURES = extract_code.TOPOLOGY_FEATURES
archived = extract_code.archived
checksum = extract_code.checksum
extraction_metadata = extract_code.extraction_metadata
features_path = extract_code.features_path
input_path = extract_code.input_path
label_map = extract_code.label_map
load_cells = extract_code.load_cells
load_cohort = extract_code.load_cohort
manifest = extract_code.manifest
patient_sort_key = extract_code.patient_sort_key
write_json = extract_code.write_json
RIDGE = train_code.RIDGE
bootstrap_auc_ci = train_code.bootstrap_auc_ci
fit_cell_model = train_code.fit_cell_model
fit_patient_model = train_code.fit_patient_model
metrics = train_code.metrics
outer_folds = train_code.outer_folds
paired_bootstrap = train_code.paired_bootstrap
patient_table_from_scores = train_code.patient_table_from_scores
score_cells = train_code.score_cells
summarize_fold = train_code.summarize_fold

OUT_STATS = RUN/'stats_301_75'


def iecv_source_rounds(cohort_sources):
    """Return the configured validation rounds and their manuscript source labels."""
    path = input_path("iecv") / "02_IECV_round_definition.csv"
    rounds = list(pd.read_csv(path).itertuples(index=False, name=None))
    labels = {"R1": "A", "R2": "B", "R3": "C"}
    if len(rounds) != len(labels) or {tag for tag, _, _ in rounds} != set(labels):
        raise ValueError("The source definition must contain each of the three IECV rounds")
    aliases = {heldout: labels[tag] for tag, _, heldout in rounds}
    if len(aliases) != len(labels) or any(
        set(training.split("+")) != set(aliases).difference((heldout,))
        for _, training, heldout in rounds
    ):
        raise ValueError("Each IECV round must train on the other two sources")

    expected_counts = {"A": 123, "B": 91, "C": 114}
    observed_counts = cohort_sources.map(aliases).value_counts().to_dict()
    if observed_counts != expected_counts:
        raise ValueError(
            f"IECV source counts differ from the fixed cohort: expected {expected_counts}, "
            f"observed {observed_counts}"
        )
    return rounds, aliases
