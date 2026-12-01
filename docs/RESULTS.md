# Results

All numbers below were produced by this repository, with the commands listed at
the end. They are reported with their uncertainty: the effect of the temporal
wavelet is **small but statistically supported** under this protocol.

## DFEW: temporal wavelet vs raw window

**Protocol.** Official DFEW 5-fold cross-validation (`EmoLabel_DataSplit`),
11,697 single-labelled clips, 7 classes. Descriptor pack: window 16 frames,
4-level Haar, `mode=periodization`, sequence 32, stride 8, `interp 1`
(57,600 sequences, 353 features). BiMamba backbone (d_model 96, 4 blocks,
d_state 16, d_conv 4, expand 2), four-layer head, 10 fixed epochs, batch 32.
Both arms use exactly the same folds, model, seed and schedule; the only
difference is `--axis temporal` vs `--axis none`.

### Per seed

| Seed | Axis | Accuracy | UAR | Weighted F1 |
|---|---|---|---|---|
| 42 | `temporal` | 60.72 ± 1.63 | 47.11 ± 1.49 | 60.08 ± 1.61 |
| 42 | `none` | 59.45 ± 1.43 | 45.58 ± 1.16 | 58.74 ± 1.26 |
| 1 | `temporal` | 60.78 ± 1.87 | 46.97 ± 1.78 | 60.09 ± 1.77 |
| 1 | `none` | 59.62 ± 1.90 | 45.72 ± 1.62 | 58.88 ± 1.78 |
| 2 | `temporal` | 60.50 ± 1.39 | 46.96 ± 1.30 | 59.94 ± 1.29 |
| 2 | `none` | 60.22 ± 1.80 | 46.36 ± 1.59 | 59.61 ± 1.67 |
| 3 | `temporal` | 60.79 ± 1.44 | 47.00 ± 1.41 | 60.15 ± 1.39 |
| 3 | `none` | 59.86 ± 1.51 | 46.32 ± 1.21 | 59.28 ± 1.39 |
| 4 | `temporal` | 60.74 ± 1.40 | 47.09 ± 1.30 | 60.13 ± 1.31 |
| 4 | `none` | 60.03 ± 1.42 | 46.20 ± 1.21 | 59.31 ± 1.31 |
| 5 | `temporal` | 60.37 ± 1.50 | 46.68 ± 1.31 | 59.78 ± 1.41 |
| 5 | `none` | 59.60 ± 1.45 | 45.94 ± 1.27 | 58.94 ± 1.41 |

Mean ± standard deviation over the five official folds, in percent.

### Pooled over six seeds

| Axis | Accuracy | UAR | Weighted F1 |
|---|---|---|---|
| `temporal` | **60.65 ± 1.49** | **46.97 ± 1.39** | **60.03 ± 1.42** |
| `none` | 59.80 ± 1.55 | 46.02 ± 1.33 | 59.13 ± 1.45 |

### Paired difference (`temporal` − `none`)

| Metric | Mean | sd | Positive folds | Per-seed means |
|---|---|---|---|---|
| Accuracy | **+0.85 pp** | 0.55 | 28/30 | +1.16, +0.28, +1.27, +0.93, +0.71, +0.77 |
| UAR | **+0.95 pp** | 0.55 | 29/30 | +1.25, +0.60, +1.53, +0.68, +0.89, +0.75 |
| Weighted F1 | **+0.90 pp** | 0.55 | 29/30 | +1.20, +0.34, +1.34, +0.88, +0.81, +0.85 |

**Statistical reading.** Folds within a seed are not independent, so the
conservative unit is the seed. With six seed-level means:

| Metric | Seed-level mean | sd | t-test | Wilcoxon |
|---|---|---|---|---|
| Accuracy | +0.85 pp | 0.35 | **p = 0.0020** | p = 0.0312 |
| UAR | +0.95 pp | 0.37 | **p = 0.0014** | p = 0.0312 |
| Weighted F1 | +0.90 pp | 0.35 | **p = 0.0015** | p = 0.0312 |

The effect is small (~1 point) but consistent in direction (28/30 and 29/30
folds) and significant at the seed level. It is a feature effect, not a
state-of-the-art claim: the encoder does most of the work.

### Class distribution and UAR

UAR is limited by Disgust (145 clips out of 11,697). No class weighting is used,
so the metric is dominated by rare classes. This affects both arms equally and
does not explain the difference.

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

Replace `--axis temporal` with `--axis none` for the ablation and change
`--seed` for the other five seeds (42, 1, 2, 3, 4, 5). `--axis channels`
reproduces the legacy channel-axis packing (385 features).

## CK+: does the LSTM+attention encoder exploit the wavelet more?

**Protocol.** 307 CK+ clips, 3,789 sequences, `interp 4`, random 5-fold
(paper-2 style), 10 fixed epochs, seed 42. Same schedule for both backbones.

| Backbone | Axis | Accuracy | UAR | Paired difference |
|---|---|---|---|---|
| LSTM + attention | `temporal` | 96.28 ± 0.91 | 95.56 ± 1.23 | **−0.98 pp** acc / **−1.20 pp** UAR |
| LSTM + attention | `none` | 97.26 ± 0.60 | 96.76 ± 0.69 | (5/5 folds negative) |
| BiMamba | `temporal` | 97.07 ± 0.51 | 96.59 ± 0.36 | −0.03 pp acc / +0.02 pp UAR |
| BiMamba | `none` | 97.10 ± 0.74 | 96.57 ± 0.81 | (mixed folds) |

**Reading.** There is no evidence that LSTM + attention exploits the temporal
wavelet *more* than BiMamba; on CK+ it is slightly worse with the wavelet, in
all five folds. Both backbones are near the ceiling (~97 %), so the comparison
is compressed, and this is a single seed. What it does suggest is that the
4–8 pp differences reported in the earlier Wavelet-LSTM work are not explained
by the LSTM encoder being more sensitive to the wavelet.

## Computational cost

The ablation is **compute-matched by construction**: `temporal` and `none` both
produce 353 features per step, so the model, FLOPs, VRAM and inference latency
are identical. The difference is a fixed, parameter-free transform applied once
during preprocessing.

Measured on a 150-frame clip (22 channels, 13 sequences):

| Stage | Time |
|---|---|
| Packing, `none` | 0.9 ms per clip |
| Packing, `temporal` (4-level DWT) | 35.5 ms per clip |
| Py-Feat descriptor extraction | ~2.2 s per video (reported in the manuscript) |

So the honest statement is: **the wavelet costs nothing at training or
inference time, and a few tens of milliseconds per clip at preprocessing time**,
two orders of magnitude below descriptor extraction and amortised by the
sequence cache. The claim "16 coefficients instead of 16 frames keeps the
compute the same" is correct at the model level; at the preprocessing level the
DWT is not free, only negligible in context.

Caveat: if bands are concatenated without compression (or wavelet packets are
used), the input width grows and the compute match is lost. This design avoids
that by keeping exactly 16 coefficients per channel.

## LIRIS-CSE: an inconclusive pilot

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

* They support a **small, consistent, statistically significant** benefit of a
  temporal per-AU wavelet transform over a raw 16-frame window on a large public
  benchmark.
* They do **not** establish that wavelets are the main driver of performance;
  the BiMamba encoder does most of the work, and the effect is ~1 pp.
* They do **not** cover the legacy cross-channel packing on DFEW yet; that arm
  (`--axis channels`) is a pending ablation.
* On CK+, a near-ceiling corpus, the temporal wavelet gives no gain for BiMamba
  and a small loss for LSTM + attention. The effect is dataset-dependent.
* The ablation is compute-matched at the model level; the DWT adds ~35 ms per
  clip at preprocessing only.

## Environment

Ubuntu 24.04, RTX 3080 10 GB, driver 580.178.04, PyTorch 2.1.2+cu121,
`mamba-ssm` 2.2.2, Python 3.9, seed-controlled training.
