# Toward Reliable Offline Object Recognition

**Confidence Calibration and Selective Prediction Under Image Degradation**  
Marcelo Esparza · Texas A&M University–San Antonio · Machine Learning and Deep Learning · Fall 2026

## Overview

This individual empirical research project investigates whether confidence calibration and selective prediction improve the reliability of image classifiers under previously unseen image degradation, and how these benefits relate to computational efficiency. The motivating application is offline visual assistance for people who are blind or have low vision, where unreliable predictions and limited computing resources may present barriers. This is a controlled benchmark study, not a deployed assistive system or a user study.

Two ImageNet-pretrained classifiers (MobileNetV3-Small and ResNet-18) are fine-tuned on CIFAR-10 and evaluated on four CIFAR-10-C corruptions at severities 1, 3 and 5. Three independently fine-tuned checkpoints per architecture (seeds 42, 43 and 44) support the comparison of uncalibrated confidence (C0), clean temperature scaling (C1), and corruption-aware temperature scaling with a held-out corruption type (C2). Selective prediction, model parameter counts, CPU inference latency and paired bootstrap intervals are also evaluated.

## Repository structure

```text
trustworthy-dl-experiment/
├── README.md
├── requirements.txt
├── Trustworthy_DL_Experiments.ipynb  # all 14 numbered executable cells and saved outputs
├── docs/
│   ├── EXPERIMENTS.md               # detailed protocol, settings and output map
│   ├── VERIFICATION.txt             # recorded offline evidence-check output
│   └── LOGITS_RELEASE.md            # inspected cache inventory and release procedure
├── scripts/
│   ├── verify_evidence.py           # offline original and derived evidence checks
│   └── analyze_feedback.py          # reproduce 14 derived feedback-analysis CSVs
└── evidence/
    ├── README.md                    # provenance, file inventory and exclusions
    ├── SHA256SUMS.txt                # unchanged hashes of original evidence
    ├── derived/                     # new analyses, provenance and separate SHA-256 manifest
    ├── dataset_splits.npz
    ├── *.csv, clean_test_results.json # pilot, training and CPU measurements
    └── final_experiments/
        ├── all_seed_metrics.csv
        ├── all_seed_risk_coverage.csv
        ├── three_seed_summary.csv
        ├── bootstrap_confidence_intervals.csv
        ├── figures/                  # original vector PDFs from Cell 13
        └── demonstration/            # original Cell 14 PNG backups
```

## Quick start: review the completed experiments

Open `Trustworthy_DL_Experiments.ipynb` in Jupyter or Google Colab. The notebook contains the saved outputs of every experiment, including training logs, checks, tables and figures. No GPU or dataset download is needed to inspect these outputs or the accompanying CSV/PDF files.

To independently check the archived summaries on a local machine:

```bash
python -m venv .venv
source .venv/bin/activate              # macOS/Linux
python -m pip install numpy pandas
python scripts/verify_evidence.py
```

The script checks evidence hashes, the four disjoint dataset partitions, expected result counts and keys, consistency between seed-42 and final results, sample standard deviations, and bootstrap point estimates. It prints the recalculated summary tables. It also verifies that all 14 derived analysis CSVs reproduce from the unchanged final CSVs, with their own provenance and SHA-256 manifest. It does not repeat model inference or the bootstrap sampling. To regenerate only the new analysis tables, run `python scripts/analyze_feedback.py`; use `--check` to compare without writing. See [derived table definitions](evidence/derived/README.md).

## Reproduce the experiments in Google Colab

The notebook is the executable research implementation; no separate application or local training CLI is required. The following procedure uses the environment for which the code was written.

1. Open [Google Colab](https://colab.research.google.com/), choose **File → Upload notebook**, and upload `Trustworthy_DL_Experiments.ipynb`.
2. Select **Runtime → Change runtime type → GPU**. Original GPU runs included an NVIDIA L4 and Tesla T4; training and Cell 12 require CUDA. The CPU benchmark intentionally uses CPU, and Cell 13 uses saved logits on CPU.
3. Ensure the runtime has the packages in `requirements.txt`. Colab generally already supplies them. Check `torch.cuda.is_available()` and print the installed versions of PyTorch and torchvision before training. The original notebook reports PyTorch `2.14.1+cu130` and torchvision `0.29.1+cu130`; versions of the remaining packages were not recorded. Avoid replacing Colab's working CUDA-enabled PyTorch installation with incompatible wheels.
4. In **Cell 1**, edit the notebook's single `OUT = Path(...)` assignment. Its default is the historical `/content/drive/MyDrive/Texas/TAMUSA/ML-DL/Trustworthy_DL_Project`. For a new reproduction, use a fresh, writable Drive directory so archived CSVs/caches do not silently skip computations; for historical replay, use the original artifact directory. Run Cell 1 and mount Drive when prompted. **After a runtime restart or any reconnect that clears Python variables, run Cell 1 again before resuming any later cell**, including Cells 6 or 9–14. No other cell overrides `OUT`, and Cell 7 loads its split only from that configured directory. Cell 1 supports CPU-only analysis/demo sessions; training and Cell 12 require a GPU. The notebook is written for Colab.
5. Run the 14 numbered code cells in order. Cells 1–5 establish seed-42 checkpoints; 6–9 generate the pilot calibration and selective-prediction outputs; 10 benchmarks CPU efficiency; 11 trains seeds 43 and 44; 12 repeats evaluation for all six checkpoints; 13 computes bootstrap intervals and saves figures; 14 runs the interactive demonstration without retraining. See [the detailed experiment guide](docs/EXPERIMENTS.md) for dependencies, recovery steps and exact outputs.
6. After Cell 2, compare the regenerated indices with `evidence/dataset_splits.npz` using `numpy.array_equal` for each of `train`, `selection`, `calibration` and `threshold`. If a library version produces different splits, use the archived indices and rebuild the Cell 2 loaders using those indices before training.
7. Compare the generated tables and figures against `evidence/`. Minor numerical differences are possible across hardware and software versions. The original CSVs and PDF figures are included for direct inspection rather than requiring an expensive rerun for grading.

Dataset and pretrained-weight downloads need internet access. The notebook downloads CIFAR-10 through torchvision and the selected CIFAR-10-C files through Hugging Face; Cell 12 retains corruption files in Drive for later sessions. Once weights and data have been obtained, inference and metric calculations do not require online services. The study did not measure end-to-end offline app performance.

## Interactive demonstration (Cell 14)

Cell 14 loads the seed-42 MobileNetV3-Small checkpoint, saved temperatures and thresholds, cached logits, and the original CIFAR-10/CIFAR-10-C images. Use the dropdown to switch between deliberately selected examples and the slider to compare Gaussian-noise severities 1, 3 and 5. The code performs inference, compares confidence and acceptance under C0/C1/C2, and saves static PNGs. If Colab widgets are unavailable, inspect the original saved examples: [error rejected (index 44)](evidence/final_experiments/demonstration/demo_image_44_severity_5.png) and [error still accepted (index 0)](evidence/final_experiments/demonstration/demo_image_0_severity_5.png). Both are severity-5 examples, not representative samples. To rerun just Cell 14, first run Cell 1 after a runtime reset, then restore the original Drive artifacts or regenerate them with Cells 1–12. Cell 14 is an interactive demonstration relevant to the course demo extra credit; award eligibility is determined by the instructor.

## Main findings

The following results come from the archived final three-seed CSVs (mean ± sample standard deviation across training seeds). Corruption averages give equal weight to the 12 tested corruption/severity settings within each seed.

| Architecture | Clean accuracy (%) | Corrupted accuracy (%) | C0 ECE (%) | C1 ECE (%) | C2 ECE (%) |
|---|---:|---:|---:|---:|---:|
| MobileNetV3-Small | 93.35 ± 0.17 | 72.65 ± 0.56 | 11.53 ± 0.96 | 9.46 ± 1.10 | **8.57 ± 1.74** |
| ResNet-18 | 93.81 ± 0.13 | 70.55 ± 0.13 | 15.31 ± 1.59 | 12.77 ± 1.64 | **11.71 ± 2.13** |

| Architecture | C0 NLL | C1 NLL | C2 NLL | Parameters | Median CPU forward pass |
|---|---:|---:|---:|---:|---:|
| MobileNetV3-Small | 0.919 | 0.869 | **0.844** | 1,528,106 | 8.72 ms |
| ResNet-18 | 1.151 | 1.052 | **1.001** | 11,181,642 | 54.82 ms |

C2 lowered average corrupted ECE relative to C1 (9.46→8.57% for MobileNet and 12.77→11.71% for ResNet), but the gain depends on corruption type. It worsened ECE for brightness and defocus blur and at severity 1 for both models. C2 was worse in 16/36 MobileNet and 18/36 ResNet seed/setting cases; MobileNet seed 42 also worsened on average (+0.227 pp). The new [per-corruption, severity and seed tables](evidence/derived/) expose this heterogeneity. C1 calibrated clean images better.

The fixed clean-selected policies missed their 95% accuracy target even on clean test images (94.23–94.65% mean accepted accuracy, approximately 98% coverage). Under Gaussian noise they still accepted 75.99–86.34% of images with only 37.99–47.20% mean accepted accuracy across model/method combinations. Incorrect responses were 38.59–53.57% of all inputs. These are macro averages over three severities within each seed, then over seeds; mean incorrect-response rates must not be reconstructed by multiplying other means. Clean C0/C1 fold copies are deduplicated, and C2's four clean fold policies are averaged within each seed. The empirical 95% validation rule is not a finite-sample risk guarantee.

At matched coverage the methods remain nearly identical. The new grid-trapezoid AURC table gives MobileNet C0/C1/C2 = 14.679/14.659/14.677 pp and ResNet = 16.869/16.834/16.832 pp. These are partial areas over **10–100% coverage**, integrating risk (%) against fractional coverage; there is no extrapolation to zero or normalization by interval width. Scalar temperature preserves the predicted class; multiclass confidence rankings can change, but these curves show little practical ranking benefit here.

MobileNet offered lower CPU latency and fewer parameters with a small clean-accuracy trade-off. The approximately 6.3× median speed ratio is from one run of 200 timed forward passes per architecture, after 30 warmups, on a shared CPU. MobileNet's 38.65 ms p95 is 4.4× its 8.72 ms median; repeated/device-specific timing is needed for stronger claims. These findings apply to the evaluated architectures, corruption settings and environment.

The original figures are available as [robustness](evidence/final_experiments/figures/robustness.pdf), [calibration](evidence/final_experiments/figures/calibration.pdf), and [risk–coverage](evidence/final_experiments/figures/risk_coverage.pdf). The bootstrap intervals are conditional on the trained checkpoints and calibration fits; they are not estimates of uncertainty across all possible training runs. Their exclusion of zero for the aggregate ECE difference does not mean that every seed or corruption favors C2, as the seed-42 reversal demonstrates.

## Limitations and artifact availability

- CIFAR-10-C uses synthetic degradation of small, ten-class images. Categories such as frogs, airplanes and ships do not represent the full set of everyday objects and tasks needed by blind users. VizWiz and real-device/user evaluation were not completed.
- C2 fits a different temperature for each held-out corruption fold. It is a controlled generalization experiment, not a single deployable temperature chosen without knowledge of corruption type.
- CPU timings are from a shared Colab x86_64 CPU, batch size 1, one thread, and exclude preprocessing, I/O and application overhead. They are not smartphone latency measurements.
- Original model checkpoints, per-image logits and image datasets are not bundled in this compact source submission. The actual Drive logits inventory contains 114 files (40.14 MB), including 78 test caches (37.61 MB). Two cache payloads were inspected; there is no public logits asset yet. See [cache inspection, source terms and practical public-release steps](docs/LOGITS_RELEASE.md). Exact bootstrap resampling requires those original logits or regenerated equivalents.
- A matched-size C2 control (750 clean + 750 corrupted examples) and averaging predictions from the three seed checkpoints are future work only. Neither experiment was performed in this revision.
- Only the two recorded framework versions are known; a complete historical environment lockfile and total GPU billing/runtime were not saved.

For data provenance, configuration, recovery, metric definitions and the mapping from experiment cells to results, see [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md). For original archived evidence and its provenance, see [evidence/README.md](evidence/README.md).

## Public code

Source code and experimental evidence are available in [mesparza942/trustworthy-dl-experiment](https://github.com/mesparza942/trustworthy-dl-experiment).
