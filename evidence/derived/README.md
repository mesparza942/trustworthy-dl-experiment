# Derived reviewer-feedback tables

These are new analyses of the two unchanged final combined CSVs, not original
notebook outputs. Generate with `python scripts/analyze_feedback.py`; verify
without rewriting with `python scripts/analyze_feedback.py --check` or the main
`python scripts/verify_evidence.py`. NumPy and pandas are the only dependencies.
`provenance.json` identifies both input SHA-256 hashes and the aggregation rules.
The separate `SHA256SUMS.txt` covers all 14 generated CSVs and that provenance
file. The original `evidence/SHA256SUMS.txt` is unchanged.

| Files | Meaning |
|---|---|
| `ece_by_corruption.csv`, `ece_by_severity.csv` | C1/C2 ECE means, sample SDs and paired differences. Average settings within each seed first. |
| `ece_case_differences.csv`, `ece_worse_counts.csv` | All 72 paired model/seed/type/severity comparisons; strict positive C2−C1 counts as worse. |
| `ece_by_seed.csv` | Mean ECE over the 12 settings for each checkpoint; exposes seed disagreement. |
| `fitted_temperatures.csv`, `temperature_summary.csv` | 6 distinct C1 and 24 distinct C2 fitted scalars from saved rows, plus mean/SD across seeds. No temperature is refitted. C1 `held_out=all` means its single fit applies to all folds. |
| `selective_by_corruption.csv` | Fixed clean-selected threshold metrics for every method/type; average three severities within seed, then seeds. |
| `gaussian_noise_by_severity.csv` | The same metrics separately at severities 1, 3 and 5, with SD across seeds. |
| `clean_fixed_threshold_by_seed.csv`, `clean_fixed_threshold_summary.csv` | Fixed-threshold clean-test metrics; identical C0/C1 fold copies removed; four C2 fold policies averaged within seed. Threshold ranges are over unique fitted policies. |
| `grid_aurc_by_setting.csv`, `grid_aurc_by_seed.csv`, `grid_aurc_summary.csv` | Trapezoidal risk-coverage area per setting, seed and method. Lower is better. |

All rates are in percent, ECE differences in percentage points (pp), and
temperatures/thresholds are unitless. Every reported SD is a sample SD across
three seed-level means. Folds and corrupted copies of the same images are not
additional independent training runs. These summaries are macro averages of
per-policy/per-setting rates, not pooled predictions. In particular, the mean
incorrect-response rate is averaged from its source values; it is not computed
by multiplying mean coverage by one minus mean accepted accuracy. Within a
source row, incorrect responses = coverage × (100 − selective accuracy) / 100.

For clean data C0 and C1 each contribute one policy per seed, while C2 contributes
four policies evaluated on the same 10,000 images. C2's reported clean value is
an average over these policies, not one universal deployable policy or 40,000
independent images. Seed means, then seed SD, preserve that distinction.

The AURC approximation integrates selective risk in percent against coverage as
a fraction, using the original 12-point grid
`[10,20,25,30,40,50,60,70,75,80,90,100]` percent. Thus
`sum((risk[i]+risk[i+1])/2 * (coverage[i+1]-coverage[i])/100)` has **pp units**.
The domain is **[0.10,1.00]**, with no estimate for [0,0.10), no extrapolation,
and no division by the 0.90 domain width. It is neither exact per-image AURC
over [0,1] nor the raw percent×percent area (which would be 100 times larger).
Areas are averaged over the 12 settings within seed, then across seeds; with
the common grid, integrating the mean curve gives the same mean area.

These tables reproduce feedback points 1, 3, 4 and 5 without training,
inference, a matched-size calibration control, seed ensembling or bootstrap
resampling. The archived bootstrap intervals remain conditional on the fixed
checkpoints, fitted temperatures and thresholds; they do not resolve seed
disagreement or establish a gain for every corruption.
