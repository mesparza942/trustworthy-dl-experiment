# Experiment protocol and reproducibility

This guide documents the actual implementation in `Trustworthy_DL_Experiments.ipynb`. Code cell numbers refer to the 14 executable cells, not the interleaved Markdown descriptions or Jupyter execution counters. The scientific computations and saved execution outputs are preserved; Cell 1 now owns the output-path configuration, and later cells require that configuration instead of overriding it.

## 1. Data and separation of experimental roles

| Partition | Images | Role |
|---|---:|---|
| Training | 45,000 | Fit model weights |
| Model selection | 2,500 | Choose checkpoint by maximum clean validation accuracy |
| Calibration | 1,500 | Fit scalar temperature(s), including synthetic calibration variants |
| Threshold selection | 1,000 | Choose abstention threshold on clean validation data |
| Official test | 10,000 | Final clean test and matching corrupted test evaluations |

The original 50,000 CIFAR-10 training images are divided by three stratified `train_test_split` calls using `random_state=42`. The same indices are used for both architectures and all seeds. The four arrays in `dataset_splits.npz` partition the training set without overlap. The test split is not used for checkpoint selection, fitting temperatures or choosing deployed thresholds.

CIFAR-10 consists of 32 × 32 RGB images of ten object classes. Images are resized to 224 × 224, converted to tensors, and normalized by ImageNet means `(0.485, 0.456, 0.406)` and standard deviations `(0.229, 0.224, 0.225)`. Corruptions are applied to native-resolution images before resizing. There is no corruption augmentation during fine-tuning.

### Data sources and access

- CIFAR-10: [official dataset page](https://www.cs.toronto.edu/~kriz/cifar.html), accessed through `torchvision.datasets.CIFAR10(download=True)`.
- CIFAR-10-C: [benchmark release](https://zenodo.org/records/2535967), Hendrycks and Dietterich (2019). The notebook retrieves only the required arrays from [YashP54/cifar10-c](https://huggingface.co/datasets/YashP54/cifar10-c), verifies file MD5 hashes, validates array shapes, and verifies label alignment with the original test split. Refer to the original dataset and mirror terms before redistributing image data; the archive does not include these images or assert an additional dataset license.
- Corruption-generation context: [Hendrycks robustness repository](https://github.com/hendrycks/robustness). Cell 8 implements the explicit CIFAR-specific parameter settings in the notebook using NumPy, OpenCV, scikit-image and Pillow. Implementation/library differences may affect exact pixel-level equivalence.
- ImageNet pretrained weights: `MobileNet_V3_Small_Weights.DEFAULT` and `ResNet18_Weights.DEFAULT` from torchvision. See [torchvision model documentation](https://pytorch.org/vision/stable/models.html) for weight details and usage terms.

CIFAR-10-C uses 50,000 images per corruption, arranged in five consecutive severity blocks of 10,000. Only severity 1, 3 and 5 are evaluated, for Gaussian noise, defocus blur, brightness and JPEG compression. Every severity block corresponds to the same underlying 10,000 test images.

The MD5 values below are the expected values in Cells 6 and 12 (the notebook reported successful verification). These are file-integrity checks, not license or provenance guarantees.

| Array | MD5 |
|---|---|
| `gaussian_noise.npy` | `ecaf8b9a2399ffeda7680934c33405fd` |
| `defocus_blur.npy` | `7d1322666342a0702b1957e92f6254bc` |
| `brightness.npy` | `0a81ef75e0b523c3383219c330a85d48` |
| `jpeg_compression.npy` | `2b9cc4c864e0193bb64db8d7728f8187` |
| `labels.npy` | `c439b113295ed5254878798ffe28fd54` |

## 2. Models and training

| Setting | Value |
|---|---|
| Architectures | MobileNetV3-Small, ResNet-18 |
| Initialization | torchvision default ImageNet-pretrained weights |
| Output head | Replace final layer with a 10-class linear classifier |
| Fine-tuning | All parameters trainable |
| Seeds | 42, 43, 44 |
| Epochs | 3 |
| Batch size | 64 |
| Optimizer | AdamW; learning rate 1e-4; weight decay 1e-4 |
| Loss | Cross-entropy |
| Checkpoint selection | Highest model-selection accuracy; strict improvement |
| Data loaders | 2 workers; shuffled training only; pinned memory |
| Randomness | Python, NumPy, PyTorch/CUDA seeds; cuDNN deterministic enabled, benchmark disabled |

Cell 11 uses a seeded `torch.Generator` for data loaders in the additional training runs, whereas the first seed-42 cells use the global seeded random state. The training procedure and data splits are otherwise the same. Deterministic flags reduce, but do not eliminate, cross-environment variation.

The seed-42 checkpoint field `validation_accuracy` is recorded as a fraction in Cells 3–4; the additional-seed checkpoints store percentages. The separate printed training logs and summary CSVs consistently report percentages. Do not combine these checkpoint metadata fields without converting their units.

### Hardware and software

Google Colab with CUDA GPUs (NVIDIA L4 reported in Cell 1; Tesla T4 in Cells 6/12 outputs). PyTorch `2.14.1+cu130`, torchvision `0.29.1+cu130`. CPU benchmarking was on an x86_64 Colab host using one PyTorch CPU thread. The exact CPU model, versions of all remaining libraries, and full GPU allocation/billing duration were not logged. The recorded epoch times across all six training runs total approximately 30.5 minutes (0.51 GPU-hours of logged training plus checkpoint-selection validation). This excludes downloads, final test evaluation, CPU analysis, idle time and other GPU usage; total billed GPU-hours are unknown.

## 3. Confidence calibration (controlled comparison)

Let `z` be the vector of ten logits, `T > 0` a scalar temperature, and `p = softmax(z/T)`. Confidence is the maximum class probability. Positive scalar temperature scaling leaves the predicted class unchanged (up to floating-point ties). It can alter confidence rankings across images in multiclass classification.

| Condition | Temperature-fitting data |
|---|---|
| C0 | No calibration: T = 1 |
| C1 | Clean 1,500-image calibration partition |
| C2 | 1,500 clean calibration images plus one degraded copy of each, excluding the test corruption type |

For each C2 fold, one corruption type is held out, and the remaining three types at severities 1, 3 and 5 form nine combinations. Assignment is approximately balanced (166 or 167 images per combination), shuffled with a deterministic fold-specific seed `2026 + fold_number` (fold order: Gaussian noise, defocus blur, brightness, JPEG compression). Cell 8 caches the generated validation folds. C2 therefore uses 3,000 calibration samples but only 1,500 distinct original images per fold. It never uses corrupted test images for fitting.

The scalar is fitted independently per architecture and training seed by minimizing mean negative log-likelihood over calibration logits with SciPy bounded scalar minimization, bounds `(0.05, 100)`, `xatol=1e-4`. The same C2 temperature is used for all three test severities within its held-out fold. There is no single universal C2 temperature in this experiment.

## 4. Metrics and selective prediction

- **Accuracy (%)**: proportion of correct top-1 predictions × 100.
- **Expected Calibration Error (ECE, %)**: 15 equal-width confidence bins on (0, 1]; sum over bins of the fraction of examples in the bin times the absolute difference between average accuracy and average confidence, multiplied by 100. Lower is better. Empty bins contribute zero.
- **Negative Log-Likelihood (NLL)**: mean negative natural log of the true-class predicted probability; computed from logits using log-sum-exp. Lower is better.
- **Coverage (%)**: accepted predictions / all test images × 100.
- **Selective accuracy (%)**: correct accepted predictions / all accepted predictions × 100; undefined if none accepted.
- **Selective risk (%)**: 100 minus selective accuracy.
- **Incorrect responses (%)**: accepted incorrect predictions / all test images × 100, not the error rate only among accepted predictions.

Two selective-prediction evaluations are distinct:

1. **Clean-selected threshold (deployment-style diagnostic).** For each model/seed/method (and C2 fold), rank the separate 1,000 clean threshold-selection images by confidence and choose the lowest threshold that admits the greatest feasible number of images while maintaining at least 95% empirical selective accuracy and accepting at least 100 images. Cell 12 considers only complete tied-confidence groups. Hold that threshold fixed on clean and corrupted tests. No feasible threshold would be represented as NaN. The final corruption results contain no missing thresholds. The target is empirical on the validation partition; it is not a safety guarantee or a test accuracy constraint.
2. **Matched coverage (retrospective diagnostic).** Sort test examples by confidence and retain the top `round(n × coverage)` examples, with stable sorting for ties. Final coverage grid: 10%, 20%, 25%, 30%, 40%, 50%, 60%, 70%, 75%, 80%, 90%, 100%. This compares selection quality at equal coverage, not a deployable threshold selected using test data.

## 5. Efficiency and statistical analysis

Cell 10 loads the two seed-42 models on CPU, counts all parameters and times forward passes on a synthetic tensor of shape `(1, 3, 224, 224)` using `torch.inference_mode()`. It uses one CPU thread, 30 warm-ups, 200 timed repetitions and `time.perf_counter()`. Report median, mean and 95th-percentile latency; exclude preprocessing and I/O. These latency measurements characterize the tested Colab host only.

Cell 12 produces 288 metric rows: 2 architectures × 3 seeds × 3 calibration conditions × 4 held-out folds × 4 severities (including severity 0 for clean data). Of these, 216 are corrupted rows. Its 3,456 risk–coverage rows use 12 coverage points per metric row. C0 and C1 clean results repeat across held-out folds; C2 clean results use the four different temperatures. Clean accuracy is deduplicated by architecture and seed. Clean calibration averages include the four C2 folds, and the repeated C0/C1 rows do not change their means.

For corruption summaries, first average the 12 corruption/severity settings within each model/seed/condition, then calculate mean and sample standard deviation (`ddof=1`) across the three seeds. This avoids treating correlated conditions as independent training runs. The original seed-42 pilot results are retained but the three-seed summary supersedes them for the final paper.

Cell 13 computes 1,000 paired bootstrap samples with NumPy RNG seed 2026. Each bootstrap sample resamples the original 10,000 test indices with replacement and applies the same sample weights to C1 and C2, across all 36 seed/corruption/severity groups per architecture. ECE is recomputed within each group from weighted confidence-bin residuals; NLL and incorrect-response differences use paired per-image contributions. The 2.5th and 97.5th percentiles form the 95% interval. A negative C2−C1 difference favors C2. The bootstrap preserves dependence among variants of the same original test image; it conditions on the fixed trained checkpoints, temperatures, and thresholds. It does not capture uncertainty from training or calibration sample selection. The three-seed standard deviations separately describe observed training-run variability.

## 6. Execution and output map

`OUT` denotes the configurable Drive output directory, initially `/content/drive/MyDrive/Texas/TAMUSA/ML-DL/Trustworthy_DL_Project`. The notebook caches intermediate arrays and predictions to reduce repeated downloads and inference.

| Code cell | Action | Main output(s) relative to OUT |
|---|---|---|
| 1 | Single OUT configuration; seed random generators, mount Drive, report CPU/GPU | Output path and runtime info; rerun after runtime reset |
| 2 | Download CIFAR-10; stratified data split | `dataset_splits.npz` |
| 3 | Fine-tune MobileNetV3-Small, seed 42 | `mobilenetv3_small_baseline.pt` |
| 4 | Fine-tune ResNet-18, seed 42 | `resnet18_baseline.pt` |
| 5 | Evaluate clean test | `clean_test_results.json` |
| 6 | Verify CIFAR-10-C and evaluate C0 | `cifar10c_c0_results.csv` |
| 7 | Fit C1, cache test logits, compare C0/C1 | `c1_temperatures.csv`, `cifar10c_c1_results.csv`, `c0_c1_comparison.csv`, `logits_cache/` |
| 8 | Generate C2 folds, fit and evaluate C2 | `c2_validation/`, `c2_temperatures.csv`, `cifar10c_c2_results.csv`, `all_calibration_results.csv` |
| 9 | Pilot selective prediction | `selective_thresholds.csv`, `selective_deployment.csv`, `selective_risk_coverage.csv`, threshold logits |
| 10 | CPU efficiency | `cpu_efficiency_results.csv` |
| 11 | Fine-tune seeds 43, 44 | Four seed-specific `.pt` checkpoints, `additional_seed_results.csv` |
| 12 | All-seed test evaluation, calibration and abstention | `final_experiments/` per-run metrics/risk CSVs, `all_seed_metrics.csv`, `all_seed_risk_coverage.csv`, `three_seed_summary.csv`, `logits/`; persisted `cifar10c_data/` |
| 13 | Consistency check, bootstrap and plots | `final_experiments/bootstrap_confidence_intervals.csv`, `figures/{robustness,calibration,risk_coverage}.pdf` |

| 14 | Interactive qualitative demonstration (seed 42, Gaussian noise) | `final_experiments/demonstration/demo_image_44_severity_5.png`, `demo_image_0_severity_5.png` (historical run) |

### Resuming a Colab runtime

- Set `OUT` only in Cell 1. Run Cell 1 after every runtime restart or reconnect that clears Python variables, including before resuming Cells 6 or 9–14. It mounts Drive and works on CPU for analysis/demo use; training Cells 3–4/11 and evaluation Cell 12 require GPU. Drive output files persist; `/content/data` and `/content/CIFAR-10-C` are temporary. Rerun Cells 1–2 before Cells 3–5 after a reset, but avoid overwriting completed checkpoints unnecessarily. Cell 6 recreates its imports and data after Cell 1. Cells 7–8 share helpers from Cells 6–7; run those in order in one session. Cell 7 uses only `OUT/dataset_splits.npz`, with no fallback to a different project folder.
- After Cell 1 configuration, Cells 9–13 restore their remaining environment independently but require the upstream saved artifacts. Cell 12 needs all six checkpoints, `dataset_splits.npz`, and the four `c2_validation/holdout_*.npz` files; it reuses seed-42 test logits when available. Cell 13 needs the final logits and metric CSVs as well as seed-42 C0/C1/C2 CSVs for its consistency check.
- After Cell 1 configuration, Cell 14 is executable once the seed-42 checkpoint, `cifar10c_data/gaussian_noise.npy` (or the runtime copy), `final_experiments/all_seed_metrics.csv`, and `final_experiments/logits/mobilenetv3_small_seed42_{clean_test,gaussian_noise_s5}.pt` are available. It may download CIFAR-10 if needed. It requires no retraining. The static PNGs provide a backup if interactive widgets cannot be restored.
- Some cells skip completed results based on existing files or rows. For a fresh run, use a fresh `OUT`; do not seed it with archived results CSVs unless deliberately restoring the original run. Never mix different training checkpoints with a pre-existing logits cache. If restarting a particular checkpoint evaluation after changing its inputs, remove the stale corresponding metrics, risk CSVs and logits before rerunning (preserve originals first).
- If the original Drive folder is available, its cached artifacts can be used for exact historical reanalysis instead of training again. Copy the relevant artifacts with their original directory structure. Do not needlessly rerun expensive training for inspection of saved outputs.

## 7. Mapping evidence to the paper

| Result | Source |
|---|---|
| Clean accuracy and clean calibration | `final_experiments/all_seed_metrics.csv` (severity 0); Cell 13 printed summary |
| Robustness by type and severity | `all_seed_metrics.csv` (C0, severity > 0), `figures/robustness.pdf` |
| Calibration mean ± SD | `three_seed_summary.csv`, `figures/calibration.pdf` |
| Clean-selected threshold trade-offs | `three_seed_summary.csv`, `all_seed_metrics.csv` |
| Matched-coverage results | `all_seed_risk_coverage.csv`, `figures/risk_coverage.pdf` |
| Paired bootstrap intervals | `bootstrap_confidence_intervals.csv` |
| Model size and latency | `cpu_efficiency_results.csv` |
| Qualitative demonstration | Cell 14; `final_experiments/demonstration/` (original selected examples, indices 44 and 0, severity 5) |

The original figure error bars in robustness/calibration are sample standard deviations across seeds, not confidence intervals. Risk–coverage curves nearly overlap; this is a measured result. The original archive does not include raw per-image logits or trained checkpoints, so the offline verification script checks saved tables, not the entire model inference or bootstrap procedure.

## 8. Interactive demonstration

Cell 14 restores the trained MobileNetV3-Small checkpoint (seed 42) and fitted temperatures and thresholds for the Gaussian-noise held-out fold. Cached clean and severity-5 predictions identify an example in which C0 accepts a wrong answer that C2 rejects, and an example in which C2 still accepts a wrong answer. The historical execution selected indices 44 and 0. The interactive controls recompute predictions on paired clean and corrupted images at severities 1, 3 and 5 and report confidence and answer/retake decisions for all three calibration conditions. The original severity-5 backup PNGs are included in `evidence/final_experiments/demonstration/`. These deliberately selected examples illustrate behavior; they are not a random sample, a new statistical evaluation, or a deployed accessibility application.

## 9. Limitations, contribution and interpretation

This is an empirical comparison of established architectures and calibration/abstention methods, not a claim of a novel calibration algorithm. Synthetic image degradation is a proxy for possible real-world visual-assistance conditions. No VizWiz experiment, real-world usability evaluation, energy benchmark, or smartphone deployment was conducted. The held-out-corruption setup tests generalization to a specified unseen corruption, but does not provide a method for knowing the corruption at inference time or choosing a universal deployable C2 temperature. The findings are bounded by the two architectures, fixed data split, three training seeds, selected corruptions and shared Colab hardware. The original study was completed as an individual course research project.

## 10. Reviewer-feedback reanalysis

Run `python scripts/analyze_feedback.py` to derive the new tables from the
unchanged `all_seed_metrics.csv` and `all_seed_risk_coverage.csv`, or append
`--check` to compare existing derived tables without rewriting them. No GPU,
training, model inference or bootstrap resampling is involved. See
[`evidence/derived/README.md`](../evidence/derived/README.md) for the complete
14-file inventory, exact fold aggregation, macro-rate denominators, and the
10–100% coverage domain of grid-trapezoid AURC in percentage-point units.
The original evidence manifest remains unchanged; derived CSVs and provenance
have their own manifest. The main verifier checks both sets.

These tables expose corruption/severity/seed heterogeneity, fitted temperatures,
clean fixed-threshold test failures and Gaussian-noise abstention failures.
Neither the matched-size calibration control nor seed ensembling was run; both
remain future work. The logits release instructions in this directory document
available caches and the steps for reproducing bootstrap results without
retraining.
