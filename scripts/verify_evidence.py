"""Validate the archived experimental evidence without training or inference.

Run from any directory with NumPy and pandas installed:
    python scripts/verify_evidence.py

This checks integrity and aggregation, not model correctness or the bootstrap
sampling itself (the original per-image logits are not in the archive).
"""
from pathlib import Path
import hashlib
import json
import subprocess
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "evidence"
FINAL = EVIDENCE / "final_experiments"
MODELS = {"MobileNetV3-Small", "ResNet-18"}
SEEDS = {42, 43, 44}
METHODS = {"C0", "C1", "C2"}
CORRUPTIONS = {"gaussian_noise", "defocus_blur", "brightness", "jpeg_compression"}
METRICS = ["accuracy_pct", "ece_pct", "nll", "coverage_pct",
           "selective_accuracy_pct", "incorrect_response_pct"]
KEYS = ["model", "seed", "condition", "held_out", "corruption", "severity"]


def require(condition, message):
    """Raise an explicit error even if Python assertions are disabled."""
    if not condition:
        raise ValueError(message)


def verify_hashes():
    """Compare each original evidence file with its archive manifest."""
    lines = (EVIDENCE / "SHA256SUMS.txt").read_text().splitlines()
    for line in lines:
        expected, relative = line.split("  ", 1)
        path = EVIDENCE / relative
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        require(actual == expected, f"SHA-256 mismatch: {relative}")
    print(f"PASS: {len(lines)} evidence file hashes")


def verify_splits():
    """Verify the archived split lengths and exact partition of 0..49,999."""
    sizes = {"train": 45000, "selection": 2500, "calibration": 1500, "threshold": 1000}
    with np.load(EVIDENCE / "dataset_splits.npz", allow_pickle=False) as splits:
        require(set(splits.files) == set(sizes), "Unexpected split names")
        arrays = []
        for key, size in sizes.items():
            values = splits[key]
            require(values.shape == (size,), f"Unexpected split size: {key}")
            require(np.issubdtype(values.dtype, np.integer), f"Non-integer split: {key}")
            arrays.append(values)
        require(np.array_equal(np.sort(np.concatenate(arrays)), np.arange(50000)),
                "Training partitions overlap or omit indices")
    print("PASS: disjoint 45,000/2,500/1,500/1,000 splits")


def load_and_validate_results():
    """Verify expected experiment combinations and metric consistency."""
    data = pd.read_csv(FINAL / "all_seed_metrics.csv")
    risk = pd.read_csv(FINAL / "all_seed_risk_coverage.csv")
    require(len(data) == 288 and not data.duplicated(KEYS).any(), "Unexpected metric rows")
    require(len(risk) == 3456 and not risk.duplicated(KEYS + ["coverage_pct"]).any(),
            "Unexpected risk-coverage rows")
    require(set(data.model) == MODELS and set(data.seed) == SEEDS
            and set(data.condition) == METHODS and set(data.held_out) == CORRUPTIONS,
            "Unexpected model, seed, calibration method or fold")
    require(set(data.severity) == {0, 1, 3, 5}, "Unexpected severities")
    corrupt = data[data.severity > 0].copy()
    clean = data[data.severity == 0].copy()
    require(len(corrupt) == 216 and len(clean) == 72, "Unexpected clean/corrupted counts")
    require((corrupt.corruption == corrupt.held_out).all() and (clean.corruption == "clean").all(),
            "Incorrect held-out or clean condition")
    require(corrupt.groupby(["model", "seed", "condition"]).size().eq(12).all(),
            "Missing corruption/severity combination")
    require(data.threshold.notna().all() and data.temperature.gt(0).all(),
            "Invalid threshold or temperature")
    require(data[data.condition == "C0"].temperature.eq(1).all(), "C0 temperature must be 1")
    require(data.groupby([k for k in KEYS if k != "condition"]).accuracy_pct.nunique().eq(1).all(),
            "Temperature scaling changed classification accuracy")
    require(set(risk.coverage_pct) == {10, 20, 25, 30, 40, 50, 60, 70, 75, 80, 90, 100},
            "Unexpected matched coverage grid")
    require(risk.groupby(KEYS).size().eq(12).all() and risk.groupby(KEYS).ngroups == len(data),
            "Incomplete coverage grid")
    require(len(data[KEYS].merge(risk[KEYS].drop_duplicates(), on=KEYS)) == len(data),
            "Risk rows do not align with metric rows")
    np.testing.assert_allclose(risk.selective_risk_pct + risk.selective_accuracy_pct, 100)
    np.testing.assert_allclose(data.incorrect_response_pct,
                               data.coverage_pct * (100 - data.selective_accuracy_pct) / 100,
                               atol=1e-8, rtol=0)
    print("PASS: 288 metric rows, 216 corrupted rows, 3,456 matched-coverage rows")
    return data, corrupt, clean, risk


def verify_pilot(corrupt):
    """Check the original rounded seed-42 calibration results against final values."""
    for method in sorted(METHODS):
        pilot = pd.read_csv(EVIDENCE / f"cifar10c_{method.lower()}_results.csv")
        final = corrupt[(corrupt.seed == 42) & (corrupt.condition == method)]
        merged = pilot.merge(final, on=["model", "corruption", "severity"],
                             suffixes=("_pilot", "_final"), validate="one_to_one")
        require(len(merged) == 24, f"Incomplete pilot comparison: {method}")
        for metric, tolerance in [("accuracy_pct", 1e-9), ("ece_pct", 0.0051), ("nll", 0.000051)]:
            np.testing.assert_allclose(merged[f"{metric}_pilot"], merged[f"{metric}_final"],
                                       atol=tolerance, rtol=0)
    print("PASS: seed-42 pilot results match final values within recorded rounding")


def verify_and_print_summaries(corrupt, clean, risk):
    """Recalculate means and sample SD across seeds, plus bootstrap point estimates."""
    seed_means = corrupt.groupby(["model", "condition", "seed"])[METRICS].mean()
    summary = seed_means.groupby(["model", "condition"]).agg(["mean", "std"])
    archived = pd.read_csv(FINAL / "three_seed_summary.csv", header=[0, 1], index_col=[0, 1])
    pd.testing.assert_frame_equal(summary, archived, check_exact=False, atol=1e-10, rtol=1e-10)
    clean_unique = clean[clean.condition == "C0"].drop_duplicates(["model", "seed"])
    initial = pd.DataFrame(json.loads((EVIDENCE / "clean_test_results.json").read_text()))
    additional = pd.read_csv(EVIDENCE / "additional_seed_results.csv")
    # The original clean JSON stores test_accuracy as a fraction.
    initial_accuracy = initial["test_accuracy"].astype(float)
    if initial_accuracy.max() <= 1:
        initial_accuracy *= 100
    initial = initial.assign(test_accuracy_pct=initial_accuracy)
    original = pd.concat([initial, additional], ignore_index=True)
    joined = clean_unique.merge(original, on=["model", "seed"], validate="one_to_one")
    require(len(joined) == 6, "Incomplete clean-test comparison")
    np.testing.assert_allclose(joined.accuracy_pct, joined.test_accuracy_pct, atol=0.0051, rtol=0)
    bootstrap = pd.read_csv(FINAL / "bootstrap_confidence_intervals.csv")
    metric_map = {"ECE (pp)": "ece_pct", "NLL": "nll", "Incorrect responses (pp)": "incorrect_response_pct"}
    require(len(bootstrap) == 6 and bootstrap.bootstrap_samples.eq(1000).all(),
            "Unexpected bootstrap summary")
    for row in bootstrap.itertuples():
        metric = metric_map[row.metric]
        expected = summary.loc[(row.model, "C2"), (metric, "mean")] - summary.loc[(row.model, "C1"), (metric, "mean")]
        np.testing.assert_allclose(row.difference, expected, atol=1e-9, rtol=0)
        require(row.ci_lower <= row.ci_upper, "Invalid bootstrap interval")
    print("PASS: summary aggregation, clean accuracy and bootstrap point estimates")
    print("\nClean accuracy (mean, sample SD):")
    print(clean_unique.groupby("model").accuracy_pct.agg(["mean", "std"]).round(3).to_string())
    print("\nCorrupted calibration (mean, sample SD):")
    print(summary[["accuracy_pct", "ece_pct", "nll"]].round(3).to_string())
    print("\nFixed clean-selected thresholds (mean, sample SD):")
    print(summary[["coverage_pct", "selective_accuracy_pct", "incorrect_response_pct"]].round(3).to_string())
    half = risk[(risk.severity > 0) & np.isclose(risk.coverage_pct, 50)]
    print("\nMatched 50% coverage (mean, sample SD):")
    print(half.groupby(["model", "condition", "seed"]).selective_accuracy_pct.mean()
          .groupby(["model", "condition"]).agg(["mean", "std"]).round(3).to_string())


def main():
    verify_hashes()
    verify_splits()
    _, corrupt, clean, risk = load_and_validate_results()
    verify_pilot(corrupt)
    verify_and_print_summaries(corrupt, clean, risk)
    sys.stdout.flush()
    subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "analyze_feedback.py"), "--check"],
        check=True)
    print("\nEvidence verification complete. No inference or bootstrap resampling performed.")


if __name__ == "__main__":
    main()
