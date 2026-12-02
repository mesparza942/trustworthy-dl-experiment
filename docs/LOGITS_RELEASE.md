# Per-image logits: inspected availability and public-release steps

Checked 2026-12-01 (America/Chicago). The connected original Drive folder
`final_experiments/logits` contains **114 `.pt` files, 40,136,754 bytes
(40.14 MB; 38.28 MiB)**. A complete paginated listing was used, not the truncated
100-item folder preview. [LOGITS_INVENTORY.csv](LOGITS_INVENTORY.csv) records the
actual filenames and uncompressed file sizes reported by Drive. The 78 clean
and corrupted test caches total **37,610,766 bytes (37.61 MB)**; the other 36 are
calibration, threshold-selection and fold-calibration caches. All 114 were
reported as not shared; there is no public logits download link to cite.

Two actual downloaded samples were inspected locally using ZIP members and
pickle opcode disassembly (without executing pickle or model inference):

| Sample | Bytes | Payload |
|---|---:|---|
| `mobilenetv3_small_seed42_clean_test.pt` | 482181 | `logits`: float32 [10000,10]; `labels`: int64 [10000] |
| `resnet18_seed44_calibration.pt` | 74053 | `logits`: float32 [1500,10]; `labels`: int64 [1500] |

Their SHA-256 hashes are respectively
`d82e4c6150077869489d20ff442c64c3c37a74e46480ae3a6dca68234faebf93` and
`ce4cd0bf16758191c16a379ec330a5bca878c5baff6fd9ceb5a7cbc9c892d3eb`.
The clean sample contains finite logits, labels 0–9, and gives 93.54% top-1
accuracy, matching the archived MobileNet seed-42 clean result. The inspected
payloads have no pixel arrays, personal identifiers, paths or credentials.
Cell 12's cache writer also saves only `logits` and `labels`. This is a
two-file payload audit plus a full filename/size inventory, not a byte-level
audit of all 114 files. No retraining or bootstrap rerun was performed.

## Licensing and privacy scope

These outputs come from public CIFAR benchmarks, not photographs supplied by
blind participants or VizWiz. CIFAR-10-C's [official release](https://zenodo.org/records/2535967)
states CC BY 4.0. The [CIFAR-10 source page](https://www.cs.toronto.edu/~kriz/cifar.html)
identifies the creators and source but does not provide an explicit license
statement there. This checkout has no project `LICENSE` file. Public GitHub
visibility alone does not establish a redistribution license for the code or
generated outputs. Keep dataset attribution and source terms separate from any
license the author elects to grant for their outputs; do not invent one.
No raw benchmark images, weights, Drive tokens or participant data are needed
to reproduce Cell 13's conditional bootstrap from its test logits.

## Practical release procedure (manual publication still required)

1. In the original Colab/Drive account, run **Cell 1** with `OUT` pointing to the
   historical experiment folder. Do not point to a fresh reproduction directory.
2. Download/copy `OUT/final_experiments/logits` locally. Keep the original `.pt`
   filenames and bytes. Select the **78 test caches** (6 `*_clean_test.pt` and
   72 `*_{corruption}_s{1,3,5}.pt` files). The 72 corrupted caches are sufficient
   for Cell 13's bootstrap; the clean caches also support independent clean
   checks. All 114 may be included if refitting/threshold replay is desired.
3. Before publication, inspect every selected cache with
   `torch.load(path, map_location="cpu", weights_only=True)` in the original
   trusted environment. Require keys exactly `{"logits","labels"}`, finite
   [10000,10] logits and [10000] integer labels 0–9 for test files, and identical
   test-label ordering across files. Check each file size against the inventory.
   Compute a SHA-256 manifest. Preserve the official test-image order: index i
   must refer to the same image in all seeds/corruptions; do not shuffle caches.
4. Include the unchanged `all_seed_metrics.csv`, `all_seed_risk_coverage.csv`,
   `bootstrap_confidence_intervals.csv`, original `evidence/SHA256SUMS.txt`,
   the new logits manifest, and instructions to put caches under
   `OUT/final_experiments/logits/`. Include the three seed-42 pilot calibration
   CSVs under `OUT/`, which Cell 13's initial consistency checks also read.
   The saved metric rows supply temperatures and thresholds; no refitting or
   checkpoint download is required. Run Cell 1, then Cell 13 on CPU in a
   temporary copy of the historical output directory. Preserve the original
   bootstrap output before Cell 13 writes its replay results.
5. Add a short data card stating architecture/seed names, CIFAR class order,
   held-out folds, test-image order, software versions, dataset citations and
   source terms, plus the author's chosen permission/license for generated
   logits. Resolve any redistribution uncertainty before publication. Avoid
   sharing the entire Drive project, which also contains unrelated artifacts.
6. Package as `trustworthy-dl-test-logits.zip` (37.61 MB before compression) and
   manually attach it to a GitHub Release or a suitable research-data archive.
   A release asset keeps binaries outside normal source history. Verify the
   download while signed out, compare hashes and then add that actual public
   URL to the README and paper. Do not claim that a private Drive link is public.

The practical release route is provided here instead of adding the binary
caches to this compact source checkout. Size is manageable; it is not a claim
that release is technically impossible. Only two caches were downloaded for
inspection, and no externally published asset or changed sharing permission
has been created. Until the full audit, permission statement and manual
publication are completed, describe the public repository as code plus
aggregate evidence, with per-image logits not yet publicly released.
