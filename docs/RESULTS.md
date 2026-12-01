# Results

All numbers below were produced by this repository, with the commands listed at
the end. They are deliberately reported with their uncertainty: the effect of
the temporal wavelet is **small and consistent in direction**, not large.

## DFEW: temporal wavelet vs raw window

**Protocol.** Official DFEW 5-fold cross-validation (`EmoLabel_DataSplit`),
11,697 single-labelled clips, 7 classes. Descriptor pack: window 16 frames,
4-level Haar, `mode=periodization`, sequence 32, stride 8, `interp 1`
(57,600 sequences, 353 features). BiMamba backbone (d_model 96, 4 blocks,
d_state 16, d_conv 4, expand 2), four-layer head, 10 fixed epochs, batch 32.
Both arms use exactly the same folds, model, seed and schedule; the only
difference is `--axis temporal` vs `--axis none`.

| Seed | Axis | Accuracy | UAR | Weighted F1 |
|---|---|---|---|---|
| 42 | `temporal` | 60.72 ± 1.63 | 47.11 ± 1.49 | 60.08 ± 1.61 |
| 42 | `none` | 59.45 ± 1.43 | 45.58 ± 1.16 | 58.74 ± 1.26 |
| 1 | `temporal` | 60.78 ± 1.87 | 46.97 ± 1.78 | 60.09 ± 1.77 |
| 1 | `none` | 59.62 ± 1.90 | 45.72 ± 1.62 | 58.88 ± 1.78 |
| 2 | `temporal` | 60.50 ± 1.39 | 46.96 ± 1.30 | 59.94 ± 1.29 |
| 2 | `none` | 60.22 ± 1.80 | 46.36 ± 1.59 | 59.61 ± 1.67 |

Mean ± standard deviation over the five official folds, in percent.

**Paired difference (`temporal` − `none`), 3 seeds × 5 folds:**

| Metric | Mean | sd | Positive folds | Per-seed means |
|---|---|---|---|---|
| Accuracy | **+0.90 pp** | 0.64 | 13/15 | +1.16, +0.28, +1.27 |
| UAR | **+1.12 pp** | 0.61 | 14/15 | +1.25, +0.60, +1.53 |
| Weighted F1 | **+0.96 pp** | 0.67 | 14/15 | +1.20, +0.34, +1.34 |

**How to read the statistics.** A paired test over the 15 fold-seed
differences gives p = 0.0001, but folds within a seed are not independent
observations, so that p-value is anti-conservative. The conservative unit is
the seed: with three seed-level means the paired t-test gives p = 0.10
(accuracy), p = 0.055 (UAR) and p = 0.09 (F1). The honest summary is therefore:
*the temporal wavelet is consistently ahead, by about one point, but three
seeds are not enough to call the effect statistically established.*

The per-fold table is in [`results/dfew_ablation_folds.csv`](../results/dfew_ablation_folds.csv).

### Class distribution and UAR

UAR is limited by Disgust (145 clips out of 11,697). No class weighting is used
in these runs, so the metric is dominated by the rare classes. This affects both
arms equally and does not explain the difference.

### Reproducing

```bash
# 1. Download EmoLabel_DataSplit from the official DFEW distribution and unzip it.
python scripts/prepare_dfew_folds.py --splits data/dfew_splits --out runs/dfew_labels_folds.csv

# 2. Build the sequence cache once (CPU, ~4.5 min, 2.5 GB).
python train.py \
    --data /path/to/DFEW_PyFeat --labels runs/dfew_labels_folds.csv \
    --cache runs/dfew_cache --interp 1 --prepare-only --out runs/dfew_temporal

# 3. One arm (GPU, ~10-20 min per arm on an RTX 3080).
python train.py \
    --data /path/to/DFEW_PyFeat --labels runs/dfew_labels_folds.csv \
    --fold-col fold --cache runs/dfew_cache --interp 1 \
    --out runs/dfew_temporal --backbone bimamba \
    --epochs 10 --fixed-epochs --axis temporal --seed 42
```

Replace `--axis temporal` with `--axis none` for the ablation. `--axis channels`
reproduces the legacy cross-channel packing (385 features).

## LIRIS-CSE: a negative/inconclusive pilot

The same comparison on LIRIS-CSE (196 clips, 12 children, subject-grouped
5-fold) did **not** resolve the question. With 10 fixed epochs the model
overfits the 12 identities quickly (training accuracy ≈ 96 %, grouped CV ≈ 46 %),
and across 3 seeds the paired difference was +0.40 pp accuracy (p = 0.78) and
−0.26 pp UAR (p = 0.82), i.e. indistinguishable.

Earlier early-stopped runs showed a larger apparent advantage (+2.25 pp
accuracy, 5/5 folds), but it did not survive fixed epochs and multiple seeds.
LIRIS is too small to measure a ~1 pp feature effect; DFEW is the corpus that
can.

## What these results do and do not say

* They support a **small, consistent** benefit of a temporal per-AU wavelet
  transform over a raw 16-frame window on a large public benchmark.
* They do **not** establish that wavelets are the main driver of performance;
  the BiMamba encoder does most of the work, and the effect is ~1 pp.
* They do **not** cover the legacy cross-channel packing on DFEW yet; that arm
  (`--axis channels`) is a pending ablation.

## Environment

Ubuntu 24.04, RTX 3080 10 GB, driver 580.178.04, PyTorch 2.1.2+cu121,
`mamba-ssm` 2.2.2, Python 3.9, seed-controlled training.
