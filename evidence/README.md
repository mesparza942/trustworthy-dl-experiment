# Archived experimental evidence

These files were copied directly from the original Google Drive directory `Trustworthy_DL_Project` and its `final_experiments` subdirectory. They are the saved results of the executed notebook, not illustrative or reconstructed data. Their filenames and directory relationships are retained. The notebook itself also preserves the original printed output and embedded figures for all 14 code cells, including Cell 14 widget output references. The two static demonstration PNGs are preserved separately so they can be viewed without an active widget runtime.

The evidence directory is read-only in intent: keep it separate from any new notebook output directory. `SHA256SUMS.txt` records the hashes of the included original evidence files, excluding this README and the manifest itself. Run `python scripts/verify_evidence.py` from the project root after installing NumPy and pandas to check the archived files and recalculate the main summary tables.

## Included files

| File | Description |
|---|---|
| `dataset_splits.npz` | Exact original training/selection/calibration/threshold indices |
| `clean_test_results.json` | Seed-42 clean test accuracy and checkpoint epochs |
| `additional_seed_results.csv` | Seed-43/44 training and clean-test results |
| `cpu_efficiency_results.csv` | Parameter counts and CPU timing statistics |
| `cifar10c_c0_results.csv`, `cifar10c_c1_results.csv`, `cifar10c_c2_results.csv` | Original seed-42 pilot metrics, 24 rows each |
| `c1_temperatures.csv`, `c2_temperatures.csv` | Pilot fitted temperatures |
| `c0_c1_comparison.csv`, `all_calibration_results.csv` | Pilot comparisons |
| `selective_thresholds.csv`, `selective_deployment.csv`, `selective_risk_coverage.csv` | Pilot selective prediction |
| `final_experiments/all_seed_metrics.csv` | 288 metric rows (216 corrupted, 72 clean fold rows) |
| `final_experiments/all_seed_risk_coverage.csv` | 3,456 matched-coverage rows |
| `final_experiments/three_seed_summary.csv` | Final grouped mean and sample standard deviation for each metric |
| `final_experiments/bootstrap_confidence_intervals.csv` | Final paired 95% bootstrap intervals |
| `final_experiments/figures/robustness.pdf` | Original vector figure for accuracy by corruption and severity |
| `final_experiments/figures/calibration.pdf` | Original vector figure for ECE and NLL |
| `final_experiments/figures/risk_coverage.pdf` | Original vector figure for selective risk at matched coverage |

| `final_experiments/demonstration/demo_image_44_severity_5.png` | Original Cell 14 example A: C2 rejects an incorrect prediction accepted by C0 |
| `final_experiments/demonstration/demo_image_0_severity_5.png` | Original Cell 14 example B: an incorrect prediction remains accepted |

The demonstration PNGs were downloaded unchanged from the original Drive output directory. They illustrate selected cases at severity 5 and do not constitute new aggregate results.

## Original artifacts not included

The six original model checkpoints, per-image logits caches, four generated C2 validation image arrays, and raw CIFAR-10/CIFAR-10-C data are not bundled to keep the submission compact and avoid unnecessary image-data redistribution. Per-run metrics and risk CSVs are omitted because the same rows are present in the combined final CSVs. The missing artifacts can be regenerated from the notebook and, for an exact replay of the historical evaluation, retrieved from the original Drive experiment directory if access is available. The verification script does not recompute predictions or resample bootstrap intervals without those logits. It verifies the archived interval point estimates against aggregate metrics.

The archived result values should be used for the final paper; the pilot files are supporting evidence rather than the final three-seed results.

## New derived analyses

`derived/` contains 14 explicitly labeled new CSV analyses and source-hash
provenance, generated only from the unchanged two combined final CSVs. These
are not original notebook outputs. Its separate SHA-256 manifest covers the
generated files; this directory's original manifest is unchanged. The main
verifier now checks both original evidence and reproducibility of the new
tables. See [aggregation rules and inventory](derived/README.md).

The two demo PNGs missing from the initial Git checkout were restored from the
local original submission package only after both matched their pre-existing
SHA-256 entries. No original CSV, figure or hash was regenerated. Actual Drive
logits availability, the limited two-file payload inspection and practical
publication steps are documented in [the logits release guide](../docs/LOGITS_RELEASE.md).
The private caches are not a public release.
