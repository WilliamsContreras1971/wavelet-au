# Results

Representative results for the two supported axes (`temporal`, `none`) and the
two supported backbones (`gru_mhap`, `bimamba`). The full historical log,
including retired configurations, is in
[`experiments/RESULTS_full_2026-12.md`](experiments/RESULTS_full_2026-12.md).

All rows use 22 channels (20 AU + valence/arousal), Haar `db1`, four levels,
`periodization`, window 16, sequence 32 and stride 8 unless stated otherwise.
Accuracy and UAR are percentages.

## DFEW

Official 5-fold split, 11,697 clips, 10 fixed epochs.

| Configuration | Interp | Accuracy | UAR |
|---|---|---|---|
| `temporal` vs `none`, 6 seeds | 4x | 60.65 vs 59.80 | 46.97 vs 46.02 |
| GRU-MHAP | 1x | **62.98** | **47.39** |
| GRU-MHAP | 2x | 61.84 | 47.26 |
| GRU-MHAP | 4x | 60.27 | 46.32 |
| BiMamba-4 | 1x | 60.68 | 47.04 |
| BiMamba-4 | 4x | 50.43 | 40.02 |

Reading:

- The temporal wavelet gives a small, consistent gain over the raw window
  (+0.85 pp accuracy, +0.95 pp UAR, 28/30 folds, seed-level p = 0.002).
- **1x interpolation is best and cheapest on DFEW.** Upsampling multiplies the
  number of sequences (57,600 → 172,979 → 397,352) without improving accuracy.
- BiMamba is much more sensitive to upsampling than GRU-MHAP.
- Window 32 with sequence 16 does not beat window 16 with sequence 32: sequence
  length matters more than window size at this scale.

## CK+ and MMI

Random sequence-level 5-fold; windows overlap and the same subject can appear on
both sides, so these numbers are **inflated** and are not subject-independent.

| Backbone | CK+ Accuracy / UAR | MMI Accuracy / UAR |
|---|---|---|
| BiMamba-4, 30 epochs early stop | **98.81 / 98.52** | **98.29 / 98.12** |
| GRU-MHAP-4, 30 epochs early stop | 97.60 / 97.20 | 86.81 / 85.45 |

The BiMamba source experts are the converged runs; the 10-epoch budget is a
separate ablation in the archived log. CK+ is near ceiling, so the feature
effect is not measurable there.

## Caveats

1. **Folds.** DFEW uses the official split; CK+/MMI use random overlapping
   sequence folds, which are not a generalisation estimate.
2. **Budget.** The 30-epoch CK+/MMI rows and the 10-epoch DFEW rows use different
   budgets; do not compare them directly.
3. **Sequence counts.** Changing window, sequence length or interpolation changes
   the number of sequences and the amount of overlap. Report it with the metric.
4. **No universal wavelet win.** The effect is corpus- and encoder-dependent.

## Reproducing

See [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md). Raw tables are under
[`results/`](../results/).
