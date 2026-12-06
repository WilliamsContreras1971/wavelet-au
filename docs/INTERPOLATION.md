# Temporal interpolation in AU sequences

The pipeline resamples each AU/VA trajectory before the DWT. This note records
the motivation, the related literature and the DFEW ablation; it is not a claim
that interpolation always helps.

## What the code does

- The descriptor table is resampled to `interp × fps` with Akima interpolation
  (`scipy.interpolate.Akima1DInterpolator`, per channel).
- The default is `--interp 4`; `1`, `2` and `4` are supported.
- Interpolation changes the number of windows and therefore the number of
  sequences, so accuracy comparisons must report the sequence count.

## Literature

### Interpolation of AU intensities

Contreras-Higuera, Crescenzi-Lanna and Ventura (2025) compare two temporal
upscaling strategies for AU sequences: AI-based frame interpolation before AU
extraction (RIFE, Super-SloMo) and **linear interpolation of the extracted AU
intensities**. They report that post-extraction linear interpolation gives the
best balance between precision and computational cost, and motivate it with the
very short CK+ clips (46 % have only 4–15 frames).

> W. Contreras-Higuera, L. Crescenzi-Lanna, C. Ventura, *High-Fidelity Temporal
> Modeling of Facial Expression: A Wavelet and LSTM Approach on Action Units
> Sequences*, Proceedings of the 3rd International Workshop on Multimodal and
> Responsible Affective Computing (2025).
> [doi:10.1145/3746270.3760236](https://dl.acm.org/doi/10.1145/3746270.3760236)

This is the closest work to the present ablation. It supports interpolating AU
intensities after extraction, but it does not isolate the factor (1 vs 2 vs 4)
and it uses linear rather than Akima interpolation.

### Frame-level interpolation for micro-expressions

MPFNet standardises micro-expression clips with a keyframe-based video frame
interpolation step before feature extraction, arguing that both downsampling
long clips and upsampling short ones can destroy motion information.

> MPFNet: A Multi-Prior Fusion Network with a Progressive Training Strategy for
> Micro-Expression Recognition, [arXiv:2506.09735](https://arxiv.org/html/2506.09735v1)

Micro-expression pipelines more generally use temporal interpolation models to
normalise clips to a common length; the motivation is the same (very short
sequences), but the interpolation happens on video frames rather than on AU
intensities.

## DFEW ablation (2026-12)

Protocol: temporal 353 features, `w16/s32`, stride 8, official 5-fold, 10 fixed
epochs, seed 42.

| Backbone | interp | Sequences | Accuracy | UAR | Train (s) |
|---|---|---|---|---|---|
| GRU-MHAP | 1 | 57,600 | **62.98** | **47.39** | **460** |
| GRU-MHAP | 2 | 172,979 | 61.84 | 47.26 | 1,113 |
| GRU-MHAP | 4 | 397,352 | 60.27 | 46.32 | 2,708 |
| BiMamba | 1 | 57,600 | **60.68** | **47.04** | 827 |
| BiMamba | 2 | 172,979 | 54.95 | 43.33 | 2,393 |
| BiMamba | 4 | 397,352 | 50.43 | 40.02 | 5,179 |

On DFEW, **i1 is best for both backbones**; upsampling adds sequences and time
without accuracy. The degradation is much larger for BiMamba. The hypothesis
that interpolation helps more on small corpora (CK+, MMI) remains open and is
being tested separately; this note will be updated with those numbers.

## Open questions

1. **Akima vs linear**: the closest paper uses linear interpolation; the code
   uses Akima. A linear arm would make the comparison exact.
2. **Factor 2 on CK+/MMI**: the small-corpus hypothesis is not yet tested under
   this standard protocol.
3. **Sequence-count confound**: i4 produces ~7× more sequences than i1 on DFEW;
   part of the accuracy change may come from overlap and fold composition rather
   than from the representation itself.
