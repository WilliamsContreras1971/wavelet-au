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

 <sup>Seed 42 is the conventional default of train.py; seeds 1–5 are additional repetitions. </sup>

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

## GRU on DFEW

The GRU backbone (bidirectional, no attention) on the same official folds,
10 fixed epochs, three seeds:

| Seed | `temporal` acc / UAR | `none` acc / UAR | Δ acc | Δ UAR |
|---|---|---|---|---|
| 42 | 62.62 / 47.07 | 60.53 / 44.86 | +2.10 | +2.21 |
| 1 | 62.88 / 47.23 | 60.61 / 44.92 | +2.27 | +2.31 |
| 2 | 62.64 / 47.01 | 60.59 / 44.83 | +2.06 | +2.18 |
| **Mean** | **62.71 / 47.10** | **60.58 / 44.87** | **+2.14 ± 0.11** | **+2.23 ± 0.07** |

Seed-level t-test: p = 0.0009 (accuracy), p = 0.0003 (UAR). The effect is about
2.5× larger than with BiMamba, and the GRU is also better in absolute terms on
this benchmark. The simplest recurrent encoder is the one that benefits most
from the wavelet.

### GRU + attention pooling

A third DFEW arm uses the same GRU with additive attention pooling instead of
a mean over steps:

| Seed | `temporal` acc / UAR | `none` acc / UAR | Δ acc | Δ UAR |
|---|---|---|---|---|
| 42 | 62.97 / 47.28 | 60.83 / 45.14 | +2.14 | +2.14 |
| 1 | 62.75 / 47.04 | 60.77 / 45.02 | +1.98 | +2.02 |
| 2 | 62.81 / 47.21 | 60.98 / 45.18 | +1.83 | +2.03 |
| **Mean** | **62.84 / 47.18** | **60.86 / 45.11** | **+1.98 ± 0.16** | **+2.07 ± 0.07** |

Seed-level p = 0.0020 (accuracy) and p = 0.0004 (UAR). Compared with the plain
GRU (+2.14 / +2.23), attention pooling leaves the wavelet effect essentially
unchanged (slightly lower delta, slightly higher absolute accuracy); the
difference is within seed noise. Attention pooling neither drives nor cancels
the benefit.

### Window 32 at sequence 16 (2026-12)

| Configuration | Window | Seq | Features | Accuracy | UAR | F1 |
|---|---|---|---|---|---|---|
| GRU, temporal | 16 | 32 | 353 | 60.20 | 46.14 | 59.03 |
| GRU, temporal | 32 | 16 | 705 | 59.84 | 45.86 | 58.66 |

Same protocol in both rows: official 5-fold split, 10 fixed epochs, seed 42,
397,352 sequences, stride 8. The 32-frame window with 16 steps does **not** help
DFEW, unlike the CK+/MMI result at sequence 16; the gain there does not transfer.
This is the configuration as requested, not an isolated window effect: the
baseline also uses 32 steps, so window and sequence length differ.

Raw rows: [`results/dfew_window32_2026_12.csv`](../results/dfew_window32_2026_12.csv).

### Standard DFEW benchmark: bands, parameters and wall-clock (2026-12)

Protocol: `w16/s32`, stride 8, official 5-fold split, 10 fixed epochs, seed 42.
The 3-band arm keeps `cA4,cD3,cD1`. Times are wall-clock on the reference
machine (RTX 3080, i9-12900K), cache and training measured separately; the data
loader is CPU-bound, so they are not portable.

| Backbone | interp | Bands | Features | Parameters | Accuracy | UAR | Cache (s) | Train (s) |
|---|---|---|---|---|---|---|---|---|
| GRU-MHAP | 4 | all | 353 | 179,206 | 60.27 | 46.32 | 1,009 | 2,708 |
| GRU-MHAP | 4 | cA4,cD3,cD1 | 243 | 179,206 | 60.11 | 46.02 | 1,019 | 3,647 |
| BiMamba | 1 | all | 353 | 603,430 | **60.68** | **47.04** | 269 | **827** |
| BiMamba | 1 | cA4,cD3,cD1 | 243 | 603,430 | 60.29 | 46.83 | 264 | 1,023 |
| BiMamba | 4 | all | 353 | 603,430 | 50.43 | 40.02 | 1,009 | 5,179 |

Two conclusions:

1. **BiMamba must run at `interp 1`** on DFEW. At `interp 4` it collapses by
   about 10 pp; the historical 60.7/47.1 baseline is the i1 configuration.
2. **The 3-band selection does not buy wall-clock time** here: it reduces the
   width from 353 to 243, but cache and training times are flat or worse
   (CPU-bound data loading dominates). The accuracy cost is small but
   consistent: −0.16 pp (GRU-MHAP) and −0.39 pp (BiMamba).

Raw rows: [`results/dfew_standard_2026_12.csv`](../results/dfew_standard_2026_12.csv).

### Interpolation factor on DFEW (2026-12)

All rows keep the temporal representation (353 features), `w16/s32`, stride 8,
official folds, 10 fixed epochs and seed 42; only the Akima factor changes.

| Backbone | interp | Sequences | Accuracy | UAR | F1 | Cache (s) | Train (s) |
|---|---|---|---|---|---|---|---|
| GRU-MHAP | 1 | 57,600 | **62.98** | **47.39** | 61.47 | 269 | **460** |
| GRU-MHAP | 2 | 172,979 | 61.84 | 47.26 | 60.63 | 514 | 1,113 |
| GRU-MHAP | 4 | 397,352 | 60.27 | 46.32 | 59.13 | 1,009 | 2,708 |
| BiMamba | 1 | 57,600 | **60.68** | **47.04** | 60.04 | 269 | 827 |
| BiMamba | 2 | 172,979 | 54.95 | 43.33 | 54.58 | 514 | 2,393 |
| BiMamba | 4 | 397,352 | 50.43 | 40.02 | 50.22 | 1,009 | 5,179 |

**i1 wins for both backbones.** On this large corpus, upsampling adds sequences
and wall-clock time without improving accuracy; i2 recovers part of the loss of
i4 but does not beat i1. The effect is much stronger for BiMamba (about −5.7 pp
from i1 to i2, another −4.5 pp to i4) than for GRU-MHAP (−1.1 pp and −1.6 pp).

This does not rule out a benefit on small corpora with very short clips: more
interpolation can give the sequence model enough steps. That is the motivation
for testing i2 on CK+ and MMI, where many clips are only a few frames long.

Related work: [`docs/INTERPOLATION.md`](INTERPOLATION.md).

Raw rows: [`results/dfew_interpolation_2026_12.csv`](../results/dfew_interpolation_2026_12.csv).

## Scale ablation: interpolation factor (DFEW, GRU)

The 2x and 4x variants were built from the same 30 fps descriptor tables as the
1x one, so they are genuine 60 and 120 fps signals. Same folds, backbone, seed
and schedule; only `interp` changes (window fixed at 16 samples).

| Interp | Axis | Accuracy | UAR | Window (real time) |
|---|---|---|---|---|
| 1x (30 fps) | `temporal` | **62.62** | 47.07 | 0.53 s |
| 1x | `none` | 60.53 | 44.86 | 0.53 s |
| 2x (60 fps) | `temporal` | 61.86 | **47.21** | 0.27 s |
| 2x | `none` | 60.28 | 45.80 | 0.27 s |
| 4x (120 fps) | `temporal` | 60.20 | 46.14 | 0.13 s |
| 4x | `none` | 58.90 | 45.12 | 0.13 s |

Paired difference `temporal` − `none`:

| Interp | Δ accuracy | Δ UAR | Per-fold Δ accuracy |
|---|---|---|---|
| 1x | **+2.10 pp** | **+2.21 pp** | +2.16, +1.49, +2.85, +2.14, +1.85 |
| 2x | **+1.58 pp** | **+1.41 pp** | +1.55, +0.92, +1.90, +2.20, +1.33 |
| 4x | **+1.30 pp** | **+1.02 pp** | +1.21, +1.02, +1.47, +1.63, +1.16 |

Two effects:

1. **Upscaling lowers absolute accuracy** on DFEW (62.6 → 61.9 → 60.2 for the
   wavelet arm; 60.5 → 60.3 → 58.9 for the raw arm). DFEW clips are long, so the
   extra samples add no information and shrink the real-time window.
2. **The wavelet advantage shrinks monotonically** with the factor (+2.10 →
   +1.58 → +1.30 pp accuracy; +2.21 → +1.41 → +1.02 UAR), but stays positive in
   all five folds at every factor. The strongest signal is at the native 30 fps.

This supports a corpus-dependent choice: CK+ needs upscaling because its clips
can be a few frames long; DFEW does not. It also argues against a blanket "4x is
better" default.

### Resolution sweep (CK+, GRU, window 16)

| Interp | Sequences | `temporal` acc / UAR | `none` acc / UAR | Δ acc | Δ UAR |
|---|---|---|---|---|---|
| 2x | 1,079 | 92.86 / 88.85 | 94.81 / 91.75 | −1.95 | −2.90 |
| 4x | 3,789 | 95.35 / 94.55 | 95.78 / 95.08 | −0.42 | −0.52 |

On CK+ the raw window wins at both factors and the gap narrows with upscaling,
the same pattern as MMI. Note that 2x keeps only 1,079 sequences versus 3,789 at
4x: with clips of a few frames, many 2x windows cannot fill a 32-step sequence.
For this corpus, 2x is not a free alternative to 4x.

## MMI: backbone comparison

205 clips after collapsing the two mirror captures, 6 classes, 7,946 sequences,
`interp 4`, random 5-fold, seed 42, 10 fixed epochs.

| Backbone | `temporal` acc / UAR | `none` acc / UAR | Δ acc | Δ UAR |
|---|---|---|---|---|
| BiMamba | **92.25 / 91.24** | 91.78 / 90.83 | +0.47 | +0.41 |
| LSTM + attention | 86.12 / 84.36 | 88.86 / 87.61 | −2.74 | −3.25 |
| GRU | 82.18 / 79.79 | 83.14 / 81.07 | −0.96 | −1.28 |

On MMI the picture reverses: BiMamba is clearly the best backbone and the only
one where the wavelet helps (slightly); the recurrent backbones lose with the
temporal transform. Note that MMI is evaluated with a random clip-level split
(not subject-disjoint) and a single seed, so these numbers are indicative and
inflated; they are not comparable to cross-dataset protocols.

### Resolution and window sweep (MMI, GRU)

Two separate sweeps. The first changes the interpolation factor with a fixed
16-sample window (the real-time span shrinks as the factor grows). The second
keeps the real-time span at ~0.53 s by scaling the window with the factor.
Random 5-fold, seed 42, 10 fixed epochs, GRU.

| Config | Interp | Window | Sequences | `temporal` acc / UAR | `none` acc / UAR | Δ acc | Δ UAR |
|---|---|---|---|---|---|---|---|
| i1w16 | 1x | 16 | 1,199 | 77.40 / 71.71 | 80.07 / 75.17 | −2.67 | −3.45 |
| i2w16 | 2x | 16 | 3,470 | 80.61 / 76.97 | 83.20 / 80.41 | −2.59 | −3.44 |
| i4w16 | 4x | 16 | 7,946 | 82.18 / 79.79 | 83.14 / 81.07 | −0.96 | −1.28 |
| i2w32 | 2x | 32 | 3,060 | 84.05 / 80.86 | 86.24 / 83.72 | −2.19 | −2.86 |
| i4w64 | 4x | 64 | 6,716 | 88.77 / 86.92 | 89.68 / 88.19 | −0.91 | −1.27 |

Three observations:

1. **On MMI the raw window beats the temporal wavelet at every configuration.**
   The gap is largest at low resolution (−2.7 pp) and narrows to about −0.9 pp
   with more samples per window, but never reverses.
2. **Absolute performance is driven by context, not by the wavelet**: going from
   a 16-sample window at 30 fps (~0.53 s) to a 64-sample window at 120 fps
   (~0.53 s) raises accuracy by ~11 pp for both arms.
3. **The "2x is enough" hypothesis is not supported here.** At fixed window,
   accuracy rises from 1x to 2x to 4x; at constant real time, the larger window
   wins. More samples per window help; the wavelet does not.

This is a single seed with random clip-level folds, so it is indicative rather
than confirmatory. It contrasts with DFEW, where the wavelet helped at 1x/16;
the sign of the effect is corpus-dependent.

## Cross-dataset view

Δ (`temporal` − `none`) in percentage points:

| Dataset | BiMamba | GRU | LSTM + attention |
|---|---|---|---|
| DFEW (official folds) | +0.85 / +0.95 | **+2.14 / +2.23** | not run (full) |
| DFEW, GRU + attention | — | +1.98 / +2.07 | — |
| MMI (random folds) | **+0.47 / +0.41** | −0.96 / −1.28 | −2.74 / −3.25 |
| CK+ (random folds) | −0.03 / +0.02 | not run | −0.98 / −1.20 |

Absolute accuracy, `temporal` arm:

| Dataset | BiMamba | GRU | LSTM + attention |
|---|---|---|---|
| DFEW | 60.65 | **62.71** | — |
| DFEW, GRU + attention | — | 62.84 | — |
| MMI | **92.25** | 82.18 | 86.12 |
| CK+ | **97.07** | — | 96.28 |

The consolidated table is in
[`results/cross_dataset_summary.csv`](../results/cross_dataset_summary.csv).

**Reading.** The wavelet is not a universal win:

* It helps on **DFEW**, the hard in-the-wild benchmark, and the gain is larger
  for the encoder with the weakest temporal prior (GRU) and smaller for BiMamba.
* It is flat or negative on **CK+** and **MMI**, both close to ceiling and both
  evaluated with random (leaky) folds.
* **LSTM + attention is never the backbone that benefits most.** This does not
  support the hypothesis that the earlier Wavelet-LSTM differences were due to
  the attention encoder being more sensitive to the wavelet.

Caveats: MMI and CK+ use one seed and random clip-level folds; all backbones
share one 10-epoch schedule (not tuned per backbone), so absolute rankings are
indicative rather than definitive.

## Converged source training (2026-12)

The CK+ and MMI source experts were retrained with the temporal `f353` pipeline
and a **30-epoch budget with early stopping on UAR** (patience 7), instead of the
10 fixed epochs used everywhere else in this document. Both use BiMamba with
four blocks (603,430 parameters) and the same preprocessing (Akima 4x, window 16,
stride 8, sequence 32, Haar level 4, 22 channels).

| Corpus | Schedule | Accuracy | UAR | Weighted F1 | Parameters | Epochs |
|---|---|---|---|---|---|---|
| CK+ | 10 fixed | 97.07 | 96.59 | 97.07 | 603,430 | 10 |
| CK+ | converged (early stop) | **98.81** | **98.52** | **98.81** | 603,430 | 22 |
| MMI | 10 fixed | 92.25 | 91.24 | 92.18 | 603,430 | 10 |
| MMI | converged (early stop) | **98.29** | **98.12** | **98.29** | 603,430 | 26 |

The apparent gain (+1.74 pp accuracy on CK+, +6.04 pp on MMI) is **confounded
with the training budget**: the 10-epoch runs were a comparability decision, not
a convergence point. The two schedules are therefore reported separately and
must not be merged into one column.

Additional caveats:

- Folds are random at sequence level and windows overlap: these numbers are
  inflated and are **not subject-independent**.
- The converged checkpoints were produced by the companion
  `wavelet-au-transfer` project, which imports this repository's `core.py`. The
  equivalent commands for this repository are in
  [`docs/REPRODUCIBILITY.md`](REPRODUCIBILITY.md); expect small differences from
  seed noise, not a different protocol.
- The published weights are in [`models/`](../models/) under CC BY-NC 4.0; the
  10-epoch checkpoints are not distributed.

Raw rows: [`results/source_training_2026_12.csv`](../results/source_training_2026_12.csv).

## GRU-MHAP, band selection and longer context (2026-12)

A bidirectional GRU with four-head attention pooling (`gru_mhap`, 179,206
parameters) was added to `core.py`. With the same 30-epoch/early-stopping budget
it reproduces the companion transfer study: CK+ 97.99/0.9781 and MMI
88.50/0.8713 (companion: 97.60/0.9720 and 88.50/0.8714).

### Band selection (`--bands cA4,cD3,cD1`)

| Corpus | Bands | Features | Sequences | Accuracy | UAR | F1 |
|---|---|---|---|---|---|---|
| CK+ | all | 353 | 3,789 | 97.99 | 97.81 | 98.00 |
| CK+ | cA4,cD3,cD1 | **243** | 3,789 | **98.15** | **97.83** | **98.15** |
| MMI | all | 353 | 7,946 | 88.50 | 87.13 | 88.38 |
| MMI | cA4,cD3,cD1 | **243** | 7,946 | **88.88** | **87.56** | **88.77** |

Keeping three of the five bands removes 31 % of the input width without a loss;
the gain is small and should be read as neutral-to-slightly-positive, not as a
new state of the art.

### Window and sequence length

`--window 32` doubles the temporal span and gives 705 features
(`22 × 32 + 1`). `--seq-len 64` doubles the number of steps and reduces the
number of sequences per clip.

| Corpus | Window | Seq | Features | Sequences | Accuracy | UAR |
|---|---|---|---|---|---|---|
| CK+ | 16 | 16 | 353 | 4,407 | 95.10 | 94.43 |
| CK+ | 32 | 16 | 705 | 3,789 | 97.65 | 97.20 |
| CK+ | 16 | 32 | 353 | 3,789 | 97.99 | 97.81 |
| CK+ | 32 | 32 | 705 | 3,178 | 99.02 | 98.88 |
| CK+ | 16 | 64 | 353 | 2,581 | 99.61 | 99.45 |
| CK+ | 32 | 64 | 705 | 2,040 | **99.71** | **99.63** |
| CK+ | 32 | 64 | 485 (bands) | 2,040 | **99.75** | 99.60 |
| MMI | 16 | 16 | 353 | 8,358 | 84.65 | 83.05 |
| MMI | 32 | 16 | 705 | 7,946 | 87.30 | 85.83 |
| MMI | 16 | 32 | 353 | 7,946 | 88.50 | 87.13 |
| MMI | 32 | 32 | 705 | 7,536 | 91.11 | 90.00 |
| MMI | 16 | 64 | 353 | 7,126 | 93.54 | 92.65 |
| MMI | 32 | 64 | 705 | 6,716 | **95.06** | **94.28** |
| MMI | 32 | 64 | 485 (bands) | 6,716 | 94.61 | 93.81 |

At a fixed sequence length of 16, the 32-frame window helps on both corpora
(CK+ +2.55 pp, MMI +2.65 pp accuracy), but 32 steps remain better than 16 steps;
the window and the sequence length should be tuned together.

The longer context helps on both corpora, but the comparison is **not
apples-to-apples**: the number of sequences falls from 3,789 to 2,040 on CK+ and
from 7,946 to 6,716 on MMI, and the random folds overlap. Longer, fewer
sequences can look better without a better model. The band reduction helps at
16/32 but is slightly worse at 32/64, so the two choices interact.

Raw rows: [`results/gru_mhap_exploration_2026_12.csv`](../results/gru_mhap_exploration_2026_12.csv).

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
* On CK+ and MMI, near-ceiling corpora, the temporal wavelet gives no gain for
  most backbones (and a small loss for LSTM + attention). The effect is
  dataset-dependent.
* On DFEW the gain is larger for GRU (+2.14 pp) than for BiMamba (+0.85 pp),
  i.e. the encoder modulates how much the feature helps.
* The ablation is compute-matched at the model level; the DWT adds ~35 ms per
  clip at preprocessing only.
* MMI/CK+ results use a single seed and random fold splits; they are indicative,
  not confirmatory.
* On DFEW, the wavelet delta decreases with the interpolation factor
  (+2.10/+2.21 at 1x, +1.58/+1.41 at 2x, +1.30/+1.02 at 4x), and absolute
  accuracy is highest at 1x. The factor is corpus-dependent.
* On CK+, the raw window wins at 2x and 4x; 2x also loses most short clips.
* A separate **converged** source-training run (30 epochs, early stopping) raises
  CK+ to 98.81/0.9852 and MMI to 98.29/0.9812 for 4-block BiMamba, but the gain
  is confounded with the epoch budget; see [Converged source training](#converged-source-training-2026-12).

## Environment

Ubuntu 24.04, RTX 3080 10 GB, driver 580.178.04, PyTorch 2.1.2+cu121,
`mamba-ssm` 2.2.2, Python 3.9, seed-controlled training.
