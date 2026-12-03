"""Regenerate the patient split and check it against the archived membership."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from sklearn.model_selection import train_test_split


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--feature-table', type=Path, required=True)
    parser.add_argument('--split-manifest', type=Path, required=True)
    args = parser.parse_args()
    directory = Path(__file__).resolve().parent
    config = json.loads((directory / "split_config.json").read_text(encoding="utf-8"))
    with args.split_manifest.open(encoding="utf-8-sig", newline="") as source:
        patients = sorted(csv.DictReader(source), key=lambda row: row["pid"])

    ids = [row["pid"] for row in patients]
    if len(set(ids)) != len(ids) or any(not pid or pid != pid.strip() for pid in ids):
        raise SystemExit("Invalid or duplicate patient IDs in the fixed split.")
    labels = [int(row["label"]) for row in patients]
    if any(label not in {0, 1} for label in labels):
        raise SystemExit("UC labels must be 0 or 1.")

    fixed = {row["pid"]: (row["split"], int(row["label"])) for row in patients}
    parameters = config["outer_cohort_split"]
    train, test = train_test_split(
        ids, test_size=parameters["evaluation_size"], stratify=labels,
        random_state=parameters["random_state"],
    )
    for role, reconstructed in (("development", train), ("evaluation", test)):
        archived = {pid for pid, (split, _) in fixed.items() if split == role}
        if set(reconstructed) != archived:
            raise SystemExit(f"Recreated {role} membership differs from the fixed manifest.")

    cell_counts = Counter()
    cell_ids = set()
    dapi_counts = Counter()
    with args.feature_table.open(encoding="utf-8-sig", newline="") as source:
        cells = csv.DictReader(source)
        for line, row in enumerate(cells, start=2):
            if fixed.get(row["pid"]) != (row["split"], int(row["label"])):
                raise SystemExit(f"Cell feature row {line} disagrees with the patient manifest.")
            if not row["cell_id"] or row["cell_id"] in cell_ids:
                raise SystemExit(f"Missing or duplicate cell ID at row {line}.")
            cell_ids.add(row["cell_id"])
            cell_counts[row["pid"]] += 1
            available = int(row['dapi_available'])
            if available not in (0, 1):
                raise SystemExit(f'Invalid DAPI indicator at row {line}.')
            dapi_counts[row['pid']] += available

    if set(cell_counts) != set(fixed):
        raise SystemExit("Patient coverage differs between the feature table and the manifest.")
    for role, expected in config["expected_counts"].items():
        patient_labels = {pid: label for pid, (split, label) in fixed.items() if split == role}
        n_patients = len(patient_labels)
        n_positive = sum(patient_labels.values())
        n_cells = sum(cell_counts[pid] for pid in patient_labels)
        if (n_patients, n_positive, n_cells) != (
            expected["patients"], expected["uc_positive"], expected["cells"]
        ):
            raise SystemExit(f"Unexpected {role} totals.")
        dapi = sum(dapi_counts[pid] for pid in patient_labels)
        print(f"{role}: {n_patients} patients, {n_positive} UC positive, {n_cells} cells, "
              f"{dapi} with DAPI, {n_cells - dapi} without DAPI.")
    print(f'Total: {sum(dapi_counts.values())} cells with DAPI, {sum(cell_counts.values()) - sum(dapi_counts.values())} without DAPI.')
    print(f"Seed {parameters['random_state']} reproduced every archived patient assignment.")


if __name__ == "__main__":
    main()
