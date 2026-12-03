# Research data formats and access

Request the complete de-identified feature table, fixed split, individual predictions and approved supplementary inputs from the corresponding authors upon reasonable request. Keep these inputs in a controlled-access location.

| Input | Contents |
| --- | --- |
| `cell_features_20.csv` | One row per cell, with `pid`, `cell_id`, `label`, `dapi_available`, `split`, and the [20 ordered descriptors](cell_features_20_schema.csv). Blank descriptors are missing. |
| `patient_split_301_75.csv` | One row per patient with [the roster fields](patient_split_301_75_schema.csv) `pid`, `label`, and `split`. |
| Supplemental archives | Roles are listed in the [example configuration](replay_config.example.json) and [analysis guide](../README.md). |

`pid` and `cell_id` are pseudonymous strings. `label` is `0` (UC-negative) or `1` (UC-positive). `dapi_available` is binary. `split` is `development` or `evaluation` and must agree with the patient roster. The schema CSVs are header-only templates.

The fixed patient split sorts IDs in ascending order, then uses `train_test_split(test_size=75, stratify=label, random_state=20261018)`. With the approved input tables, use [the validation and replay commands](../../README.md#reproduce-the-fixed-30175-analysis). The validator checks exact patient membership and reports aggregate DAPI coverage by cohort.
