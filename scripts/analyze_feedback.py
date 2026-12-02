"""Derive reviewer-requested tables from archived CSVs; no inference or fitting.

Run: python scripts/analyze_feedback.py [--check]
--check compares the shipped tables to recomputed values without writing files.
All differences are C2 minus C1. Rates use percent; differences use pp.
"""
from pathlib import Path
import argparse
import hashlib
import json

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FINAL = ROOT / "evidence" / "final_experiments"
OUTPUT = ROOT / "evidence" / "derived"
SOURCES = ["all_seed_metrics.csv", "all_seed_risk_coverage.csv"]
GRID = np.array([10, 20, 25, 30, 40, 50, 60, 70, 75, 80, 90, 100])
RATES = ["coverage_pct", "selective_accuracy_pct", "incorrect_response_pct"]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def summarize(frame, keys, metrics):
    """Input has one value per seed/group; SD is across three seed means."""
    grouped = frame.groupby(keys, sort=True)[metrics].agg(["mean", "std"])
    grouped.columns = [f"{metric}_{stat}" for metric, stat in grouped.columns]
    return grouped.reset_index()


def derive_tables(data, risk):
    require(len(data) == 288 and len(risk) == 3456, "Unexpected source row counts")
    keys = ["model", "seed", "condition", "held_out", "corruption", "severity"]
    require(not data.duplicated(keys).any(), "Duplicate metric rows")
    require(not risk.duplicated(keys + ["coverage_pct"]).any(), "Duplicate risk rows")
    require(set(data.seed) == {42, 43, 44}, "Unexpected seeds")
    corrupt = data[data.severity > 0].copy()
    require(len(corrupt) == 216 and (corrupt.corruption == corrupt.held_out).all(),
            "Unexpected held-out settings")
    compare = corrupt[corrupt.condition.isin(["C1", "C2"])].pivot(
        index=["model", "seed", "corruption", "severity"],
        columns="condition", values="ece_pct").reset_index()
    require(len(compare) == 72 and compare[["C1", "C2"]].notna().all().all(),
            "Incomplete paired ECE settings")
    compare = compare.rename(columns={"C1": "c1_ece_pct", "C2": "c2_ece_pct"})
    compare.columns.name = None
    compare["c2_minus_c1_pp"] = compare.c2_ece_pct - compare.c1_ece_pct
    compare["c2_worse"] = compare.c2_minus_c1_pp > 0
    tables = {"ece_case_differences.csv": compare}
    for dimension in ["corruption", "severity"]:
        seed_means = compare.groupby(["model", "seed", dimension], as_index=False)[
            ["c1_ece_pct", "c2_ece_pct", "c2_minus_c1_pp"]].mean()
        tables[f"ece_by_{dimension}.csv"] = summarize(seed_means, ["model", dimension],
            ["c1_ece_pct", "c2_ece_pct", "c2_minus_c1_pp"])
    tables["ece_by_seed.csv"] = compare.groupby(["model", "seed"], as_index=False)[
        ["c1_ece_pct", "c2_ece_pct", "c2_minus_c1_pp"]].mean()
    counts = compare.groupby("model", as_index=False).agg(
        cases=("c2_worse", "size"), c2_worse_cases=("c2_worse", "sum"))
    counts["c2_better_cases"] = compare.groupby("model").c2_minus_c1_pp.apply(
        lambda x: int((x < 0).sum())).to_numpy()
    counts["tied_cases"] = counts.cases - counts.c2_worse_cases - counts.c2_better_cases
    tables["ece_worse_counts.csv"] = counts

    # Fitted values are repeated across severities, and C1 across held-out folds.
    temp = corrupt[corrupt.condition.isin(["C1", "C2"])][
        ["model", "seed", "condition", "held_out", "temperature"]].copy()
    temp.loc[temp.condition == "C1", "held_out"] = "all"
    tkeys = ["model", "seed", "condition", "held_out"]
    require(temp.groupby(tkeys).temperature.nunique().eq(1).all(),
            "Inconsistent repeated temperature")
    temp = temp.drop_duplicates(tkeys).sort_values(tkeys).reset_index(drop=True)
    require(len(temp) == 30, "Expected 6 C1 and 24 C2 temperature fits")
    tables["fitted_temperatures.csv"] = temp
    tables["temperature_summary.csv"] = summarize(temp,
        ["model", "condition", "held_out"], ["temperature"])

    seed_selective = corrupt.groupby(["model", "seed", "condition", "corruption"],
                                     as_index=False)[RATES].mean()
    tables["selective_by_corruption.csv"] = summarize(seed_selective,
        ["model", "condition", "corruption"], RATES)
    tables["gaussian_noise_by_severity.csv"] = summarize(
        corrupt[corrupt.corruption == "gaussian_noise"],
        ["model", "condition", "severity"], RATES)

    # C0/C1 clean rows repeat the SAME policy in all four fold labels.
    # C2 has four distinct fold policies on the SAME 10,000 clean images.
    # Average those policies WITHIN seed; never treat folds as new seed/test samples.
    clean = data[data.severity == 0].copy()
    clean_keys = ["model", "seed", "condition"]
    metrics = ["accuracy_pct", "ece_pct", "nll", "threshold"] + RATES
    repeated = clean[clean.condition != "C2"]
    require(repeated.groupby(clean_keys)[metrics].nunique().eq(1).all().all(),
            "C0/C1 clean policies differ by fold; cannot deduplicate")
    policies = pd.concat([repeated.drop_duplicates(clean_keys), clean[clean.condition == "C2"]])
    clean_seed = policies.groupby(clean_keys, as_index=False)[metrics].mean()
    fold_info = policies.groupby(clean_keys, as_index=False).agg(
        fold_policies=("held_out", "size"), threshold_min=("threshold", "min"),
        threshold_max=("threshold", "max"))
    clean_seed = clean_seed.merge(fold_info, on=clean_keys, validate="one_to_one")
    tables["clean_fixed_threshold_by_seed.csv"] = clean_seed
    clean_summary = summarize(clean_seed, ["model", "condition"], metrics)
    ranges = policies.groupby(["model", "condition"], as_index=False).agg(
        threshold_min=("threshold", "min"), threshold_max=("threshold", "max"),
        fitted_policies=("threshold", "size"))
    tables["clean_fixed_threshold_summary.csv"] = clean_summary.merge(
        ranges, on=["model", "condition"], validate="one_to_one")

    # Integrate risk in PERCENT against coverage as a FRACTION: result in pp.
    # This is a partial-grid approximation over [0.10, 1.00], not full [0, 1]
    # AURC, not divided by domain width, and not an exact per-image curve.
    aurc_rows = []
    for key, group in risk[risk.severity > 0].groupby(keys, sort=True):
        group = group.sort_values("coverage_pct")
        np.testing.assert_array_equal(group.coverage_pct, GRID)
        x = group.coverage_pct.to_numpy() / 100
        y = group.selective_risk_pct.to_numpy()
        area = np.sum(np.diff(x) * (y[:-1] + y[1:]) / 2)
        aurc_rows.append(dict(zip(keys, key), grid_aurc_pp=area,
                             coverage_min_pct=10, coverage_max_pct=100))
    aurc = pd.DataFrame(aurc_rows)
    require(len(aurc) == 216, "Incomplete corrupted risk curves")
    tables["grid_aurc_by_setting.csv"] = aurc
    aurc_seed = aurc.groupby(["model", "seed", "condition"], as_index=False).grid_aurc_pp.mean()
    tables["grid_aurc_by_seed.csv"] = aurc_seed
    summary = summarize(aurc_seed, ["model", "condition"], ["grid_aurc_pp"])
    summary["coverage_min_pct"] = 10
    summary["coverage_max_pct"] = 100
    summary["grid_points"] = len(GRID)
    tables["grid_aurc_summary.csv"] = summary
    return tables


def provenance():
    return {
        "sources_sha256": {name: hashlib.sha256((FINAL / name).read_bytes()).hexdigest()
                           for name in SOURCES},
        "method": "Existing CSV reanalysis only; no retraining, inference, calibration fit or bootstrap resampling.",
        "aggregation": "Equal settings within seed, then mean/sample SD across seeds 42/43/44. C0/C1 clean fold duplicates removed; C2 clean fold policies averaged within seed.",
        "differences": "C2 minus C1; positive ECE difference means worse C2 calibration.",
        "grid_aurc": "Trapezoids of risk (%) against fractional coverage over [0.10,1.00]; pp units; no extrapolation to zero and no normalization by 0.90.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    tables = derive_tables(pd.read_csv(FINAL / SOURCES[0]), pd.read_csv(FINAL / SOURCES[1]))
    metadata = provenance()
    if args.check:
        require({p.name for p in OUTPUT.glob("*.csv")} == set(tables), "Derived file inventory differs")
        for name, frame in tables.items():
            pd.testing.assert_frame_equal(frame, pd.read_csv(OUTPUT / name),
                                          check_exact=False, atol=1e-9, rtol=1e-10)
        require(json.loads((OUTPUT / "provenance.json").read_text()) == metadata,
                "Derived provenance does not match source files/method")
        paths = [OUTPUT / n for n in tables] + [OUTPUT / "provenance.json"]
        expected_lines = {f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}" for p in paths}
        require(set((OUTPUT / "SHA256SUMS.txt").read_text().splitlines()) == expected_lines,
                "Derived SHA-256 manifest mismatch")
        print(f"PASS: {len(tables)} derived CSVs reproduce from the original evidence; provenance and hashes match")
    else:
        OUTPUT.mkdir(exist_ok=True, parents=True)
        for name, frame in tables.items():
            frame.to_csv(OUTPUT / name, index=False, float_format="%.12g", lineterminator="\n")
        (OUTPUT / "provenance.json").write_text(json.dumps(metadata, indent=2) + "\n")
        paths = sorted([OUTPUT / n for n in tables] + [OUTPUT / "provenance.json"])
        (OUTPUT / "SHA256SUMS.txt").write_text("".join(
            f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n" for p in paths))
        print(f"Wrote {len(tables)} derived CSVs to {OUTPUT}")


if __name__ == "__main__":
    main()
