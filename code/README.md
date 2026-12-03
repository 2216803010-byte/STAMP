# Analysis and reproduction

Run commands from the repository root. The archived environment used Python 3.10.21. Run `python -m pip install -r code/requirements.txt` for image analysis and supplementary dependencies. The [project README](../README.md) gives the fixed 301/75 replay and Table S9 commands.

## Main Python workflow

### Segment a full field

Supply a full-field TIFF and its trained K17 YOLO `.pt` checkpoint. Paired segmentation also requires the corresponding DAPI TIFF and trained DAPI `.npz` model. Obtain weights through the project authors. For a paired field on the documented 2048/1024 acquisition grids:

```powershell
python code/01_main/00_Segmentation.py --image path/to/k17_field.tif --dapi path/to/dapi_field.tif --weights path/to/k17.pt --dapi-model path/to/dapi.npz --registration nominal-2x --output segmentation_example
```

For K17 alone, use `--image`, `--weights`, and `--output`. The paired command uses nominal 2× registration. Each detected cell produces a TIFF crop and a same-name PNG mask. The manifest records source coordinates. Use instance-segmentation weights to generate K17 masks. The manuscript provides visual contour examples and reports that independent quantitative mask-overlap measurements were unavailable.

### Extract features from demonstration crops

```powershell
python code/01_main/01_extract.py --k17 code/examples/case_01/K17/1-1-01_3_0.tif --dapi code/examples/case_01/DAPI/1-1-01_3_0.tif --patient-id demo_01 --cell-id cell_01 --output demo_01_features.csv
python code/01_main/01_extract.py --k17 code/examples/case_02/K17/2-1-01_3_0.tif --dapi code/examples/case_02/DAPI/2-1-01_3_0.tif --patient-id demo_02 --cell-id cell_01 --output demo_02_features.csv
```

Each record begins with a K17 crop. The corresponding DAPI crop and binary masks are optional. A multi-cell table uses the same patient ID for all of the patient's cells and a distinct cell ID on every row.

### Train and predict with your own table

```powershell
python code/01_main/02_train.py --features train_features.csv --model stamp_model.json
python code/01_main/03_test.py --features test_features.csv --model stamp_model.json --output predictions.csv
```

Training needs binary patient labels and at least five patients per class with the default five-fold setting. Prediction gives a probability and ten summaries per patient. To use the frozen paper model, specify `--model code/verification/results/ridge_301_75/model_parameters.json`.

## Supplementary entries

Set `$env:STAMP_CONFIG` in PowerShell to your approved input configuration. See the [example configuration](data/replay_config.example.json). Relative paths are resolved against the configuration's directory. Use `$env:STAMP_RUN_DIR` to keep patient-level results in a controlled local directory.

| Command | Analysis | Additional input |
| --- | --- | --- |
| `python code/02_supplementary/01_bayesian.py --from-archive` | Full Bayesian model summaries and diagnostics | `archive` with 16 full-model posterior fits. Use `--refit` for new sampling. |
| `python code/02_supplementary/02_topology_increment.py` | Topology increment, conditional adjustment and Stage 1 signs | `early_topology`, `early_topology_adjusted` |
| `python code/02_supplementary/03_dapi_sampling_age_sex.py` | DAPI-complete comparison, Figure S3 cell sampling, age and sex adjustment | `patient_source` (path to `patient_source.csv`), `sampling_data`, `final_revision_data`. Age/sex adjustment also uses the cohort inputs listed for `05_clinical_comparison.py` below, except `clinical_validation`. |
| `python code/02_supplementary/04_leave_one_source_out.py` | Three-source internal–external validation | `iecv` with `00_source_mapping_376.csv` and `02_IECV_round_definition.csv`; `archive` and `workbook` |
| `python code/02_supplementary/05_clinical_comparison.py` | Paired cytology, threshold sweep and combined model | `archive`, `workbook`, `clinical_book`, `clinical_audit`, `clinical_validation`, `iecv` with `00_source_mapping_425.csv` and `02_IECV_round_definition.csv` |
| `python code/02_supplementary/06_decision_curves_and_uncertainty.py` | Decision curves and posterior uncertainty | Full Bayesian archive replay, or specify `--bayes-dir` |
| `python code/02_supplementary/07_stage2_stability.py` | Stage 2 signs and repeated OOF stability | Fixed Ridge training outputs |
| `python code/02_supplementary/08_resplit_table_s9.py` | Table S9 from archived metrics | [Table S9 inputs and commands](../README.md#supplementary-tables) |
| `python code/02_supplementary/09_calibration.py` | Ridge calibration intercept, slope and O:E intervals, and Bayesian calibration slopes | Fixed Ridge replay and Bayesian full-model posterior means |

The workbook-based commands validate the fixed cohort against the split manifest in `archive`. When the archive also contains `results/ridge_301_75/ridge_paired.csv`, the workbook identifiers and outcomes for the paired evaluation cohort are cross-checked against it.

The paired clinical model uses archived STAMP development predictions in the 248 patients with eligible four-category cytology. The Youden cutoff rounds to `0.602`, and the manuscript uses `0.60` as its reference cutoff. The sweep uses `0.1` through `0.9` in the 59 paired evaluation patients. See the [paired audit](verification/results/clinical_301_75/paired_audit.json).

For the controlled image smoothing analysis described in the Methods, request the archived feature tables for the fixed 75-patient evaluation cohort. Use `03_test.py --features` with each approved table and the same frozen `model_parameters.json`. The model uses the fixed Stage 1 representation, development-derived cell cutoff and Stage 2 parameters for every table. The archived feature workflow applies controlled image smoothing before feature extraction with fixed masks and channel pairing.

See [aggregate results](verification/results/), [data access](data/README.md), and [model mathematics](../docs/feature_mathematics.md).
