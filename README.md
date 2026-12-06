# Wavelet-AU

**Temporal wavelets applied to sequences of facial AUs and VA values ​​for predicting facial emotions in short clips.**

[![License: Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)
[![Python 3.11](https://img.shields.io/badge/python-3.11-3776AB.svg)](https://www.python.org/)
[![PyTorch 2.1.2](https://img.shields.io/badge/PyTorch-2.1.2-EE4C2C.svg)](https://pytorch.org/)
[![tests](https://github.com/WilliamsContreras1971/wavelet-au/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/WilliamsContreras1971/wavelet-au/actions/workflows/tests.yml)

<p align="center">
  <img src="https://github.com/user-attachments/assets/5a091175-c9ea-48e7-af67-d8b9bdff4a0c" width="418" alt="Figure 1: temporal wavelet decomposition of Action Unit sequences, sample AU12">
  <br>
  <sub><em>Figure 1. Temporal wavelet decomposed Action Unit sequences:<br>
  sample AU12 (Contreras-Higuera et al., 2025). © ACM 2025.</em></sub>
</p>

A compact, self-contained toolkit that enables the **training of custom models** (`.pth`) 
to **predict facial emotions** from clips, using facial Action Units (AU) and valence/arousal (V-A) 
values ​​extracted via Py-Feat. A sequence classifier (BiMamba, GRU, GRU with multi-head attention pooling, or
LSTM) sits on top of the wavelet features.

**16-frame window** (≈0.13 s after the 4× interpolation upscale) · **6 basic emotions in the
demo model** · **GRU, GRU-MHAP, LSTM or BiMamba** · **CPU or GPU (BiMamba needs CUDA)** ·
**no dataset download**

The point of the repository is the feature stage: for every AU trajectory, a
four-level Haar DWT is computed **along time** over a 16-frame window, giving 16
coefficients per channel. With 20 AUs + valence + arousal this is
`22 × 16 + 1 = 353` features per sequence step. Nothing here is tied to a
particular dataset, paper or experiment: you bring a folder of descriptor CSVs
and a label file, and you get a trained model plus cross-validated metrics.

## How it works

Training and inference share the same preprocessing: Py-Feat extracts the Action
Units and valence/arousal, the trajectory is upsampled 4x with **Akima
interpolation**, and the Haar DWT turns each 16-frame window into 16 coefficients
per channel. Only the last step differs.

```
TRAINING
  video dataset -> AU + V-A extraction (Py-Feat) -> Akima upsample 4x
                -> Haar DWT, 16-frame windows -> train / validate
                -> GRU . LSTM . BiMamba -> model.pth

INFERENCE
  subject video -> AU + V-A extraction (Py-Feat) -> Akima upsample 4x
                -> Haar DWT, 16-frame windows -> model.pth -> emotion
```

## Try it

CPU only, no dataset download: install the minimal environment and run the
published demo checkpoint on the author's own example clips.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-gru.txt

python demo_predic.py --model models/mmi_gru_temporal.pth --data examples/own_clips
```

Expected output (one block per clip):

```
happiness.csv | 37 sequences | Happiness (0.710)
  Anger 0.015 · Disgust 0.019 · Fear 0.090 · Sadness 0.016 · Surprise 0.150
```

The checkpoint is self-describing: `predict.py` and `demo_predic.py` read the
window, the interpolation factor and the class list from its metadata, so there
are no flags to repeat and no configuration to keep in sync.

## Train your own model

```bash
python train.py --data your_folder --labels labels.csv --backbone gru --out runs/mine
python predict.py --model runs/mine/model.pth --data your_folder --out predictions.csv
```

`train.py` runs 5-fold cross-validation and then fits a final model on 100 % of
the data. See the [data contract](#data-contract) for the expected CSV layout.

## Repository layout

```
wavelet-au/
├── core.py        # features, dataset, models, metrics, checkpointing
├── train.py       # CSV folder + labels -> model.pth + metrics.json
├── predict.py     # model.pth + CSV folder -> predictions.csv
├── demo_predic.py # compact, human-readable predictions
├── extract.py     # Py-Feat extractor with main-face filtering
├── models/        # small non-commercial demo checkpoint + model card
├── examples/      # synthetic generator + own example clips
├── tests/         # wavelet correctness, shapes, GRU forward, metrics
└── docs/          # method, data contract
```

## Contents

- [How it works](#how-it-works)
- [Try it](#try-it)
- [Train your own model](#train-your-own-model)
- [Repository layout](#repository-layout)
- [Installation](#installation)
- [Data contract](#data-contract)
- [Quick start](#quick-start)
- [The wavelet contract](#the-wavelet-contract)
- [Metrics](#metrics)
- [Fixed-epoch mode](#fixed-epoch-mode)
- [Cross-validation and leakage](#cross-validation-and-leakage)
- [Results](#results)
- [Pretrained demo model](#pretrained-demo-model)
- [Computational cost and memory](#computational-cost-and-memory)
- [What is not included](#what-is-not-included)
- [References](#references)
- [Licence](#licence)

## Installation

### Minimal CPU setup (GRU, demos)

The default backbone is a GRU and runs on CPU. One command installs everything
needed for training, inference and the demo:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-gru.txt
```

That file pins a CPU build of PyTorch plus the runtime libraries. It does **not**
install `mamba-ssm`, so the BiMamba backbone stays unavailable; everything else
(GRU, GRU+attention, `predict.py`, `demo_predic.py`, the tests) works.

### Full setup (BiMamba)

For the BiMamba backbone you need a CUDA build of PyTorch and the compiled
Mamba kernels:

```bash
pip install torch==2.1.2 torchvision==0.16.2 torchaudio==2.1.2 \
    --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```


```bash
pip install torch==2.1.2 --index-url https://download.pytorch.org/whl/cu121
pip install causal-conv1d==1.3.0.post1 --no-build-isolation
pip install mamba-ssm==2.2.2 --no-build-isolation
```

The GRU backbone (default) runs anywhere, including CPU. `--backbone lstm_attn`
provides the Wavelet-LSTM encoder (LSTM + self-attention + attention pooling) in
PyTorch, so the three backbones share one environment and one head. The extractor has its own extra:

```bash
pip install -r requirements-extraction.txt
```

## Data contract

`--data` is a directory containing one CSV per clip, anywhere below it.
Each CSV needs one row per frame and columns named `AU*` (at least one,
ideally the 20 standard AUs), plus optional `valence` / `arousal`:

```
index,AU01,AU02,...,AU43,gaze_pitch,gaze_yaw,gaze_angle,valence,arousal
0,0.13,0.0,...,0.04,0.16,0.04,0.17,-0.18,-0.16
```

`gaze_*` columns are ignored. See [`docs/DATA.md`](docs/DATA.md).

Labels come from a CSV with `file,label` (and optionally `subject`):

```csv
file,label,subject
S001-001.csv,happiness,S001
S001-002.csv,sadness,S001
```

If no label file is given, the parent directory name is used as the label.

## Quick start

```bash
# 1. Synthetic demo data (no dataset needed)
python examples/make_synthetic.py --out data/synthetic

# 2. Train (5-fold CV + final model on 100 % of the data)
python train.py --data data/synthetic --labels data/synthetic/labels.csv \
    --backbone gru --out runs/demo

# 3. Predict
python predict.py --model runs/demo/model.pth --data data/synthetic \
    --out runs/demo/predictions.csv

# 3b. Compact demo output (one block per file)
python demo_predic.py --model runs/demo/model.pth \
    --data data/synthetic/happiness_000.csv

# 3c. Try the published demo checkpoint on the author's own example clips
python demo_predic.py --model models/mmi_gru_temporal.pth \
    --data examples/own_clips

# 4. Extract AU+VA from your own videos
python extract.py /path/to/videos -o data/my_extractions --min-face-ratio 0.05
```

## The wavelet contract

| Setting | Value | Meaning |
|---|---|---|
| `--window` | 16 frames | temporal window; `16 = 2^4` |
| `--level` | 4 | Haar decomposition levels |
| `--wavelet` | `db1` | Haar |
| `--mode` | `periodization` | boundary handling (`symmetric` optional) |
| `--axis` | `temporal` | DWT per channel along time |
| `--bands` | all | subset of bands to keep, e.g. `cA4,cD3,cD1` |

With `--axis temporal`, each channel yields `1 + 1 + 2 + 4 + 8 = 16`
coefficients; 22 channels → 352; plus one normalised timestamp → **353**.
`--axis none` flattens the raw 16 × 22 window and also gives 353 features, which
makes it a fair ablation of the wavelet itself. `--bands` keeps only the listed
subbands (for a 16-frame channel and level 4, `cA4,cD3,cD1` keeps 11 of the 16
coefficients, so the step width becomes `22 × 11 + 1 = 243`). `--axis channels` reproduces the
legacy channel-axis transform (385 features) and is kept only for comparison.

<p align="center">
  <img width="560" alt="Figure 2: wavelet decomposition of an Action Unit trajectory" src="https://github.com/user-attachments/assets/96ea35e4-062c-494e-a8b6-254dac84eaf0">
  <br>
  <sub><em>Figure 2. Wavelet decomposition of an Action Unit trajectory
  (Contreras-Higuera, n.d.).</em></sub>
</p>

The test suite asserts that:

1. each channel produces 16 coefficients;
2. `waverec` reconstructs the window (error < 1e-10);
3. perturbing `AU01` changes only the coefficients of `AU01`;
4. both `temporal` and `none` produce 353 features.

## Metrics

Training reports, per fold and as mean ± standard deviation:

- **Accuracy**
- **UAR** — unweighted average recall (macro recall), the useful metric when
  classes are imbalanced
- **Weighted F1**

Note that WAR (weighted average recall) is identical to accuracy for
single-label classification, so it is not reported separately.

## Fixed-epoch mode

`--fixed-epochs` disables early stopping: every fold runs exactly `--epochs`
iterations and the reported metrics are those of the last epoch. Use it when the
validation split is too small for a stable early-stopping signal; report it
alongside (not instead of) the early-stopped result.

## Cross-validation and leakage

The default is a plain random 5-fold at sequence level. Adjacent sequences
overlap, so this protocol leaks temporal context and **overestimates
performance**. It is fine for a smoke test or for comparing two feature sets on
the same split, but not as a generalisation estimate.

If your label file has a `subject` column, pass `--group-col subject` to use a
grouped split (`StratifiedGroupKFold`), which prevents the same subject from
appearing on both sides. Use it for any number you intend to report.

## Results

A six-seed comparison on **DFEW** (official 5-fold, 11,697 clips) isolates the
feature transform: same folds, same model, same schedule, only the axis changes.

| Metric | `temporal` | `none` | Paired difference |
|---|---|---|---|
| Accuracy | 60.65 % | 59.80 % | **+0.85 pp** (28/30 folds, seed-level p = 0.002) |
| UAR | 46.97 % | 46.02 % | **+0.95 pp** (29/30 folds, seed-level p = 0.001) |

The effect is small but consistent and statistically supported at the seed
level, and it depends on the encoder: with a plain GRU the DFEW gain is
**+2.14 pp** accuracy / **+2.23 pp** UAR (3 seeds), about 2.5× the BiMamba gain.
On CK+ and MMI (near-ceiling, random folds) the gain disappears or reverses, and
LSTM + attention is never the backbone that benefits most. The ablation is
compute-matched at the model level: both variants use 353 features, so training
and inference cost the same. Full tables, statistics, caveats and reproduction
commands are in [`docs/RESULTS.md`](docs/RESULTS.md).

A pilot on LIRIS-CSE (196 clips, 12 children) was inconclusive: the model
overfits 12 identities too quickly for a ~1 pp feature effect to be measurable.

## Pretrained demo model

[`models/mmi_gru_temporal.pth`](models/mmi_gru_temporal.pth) is a small
bidirectional-GRU checkpoint (562 KB, 141,670 parameters) for trying
`demo_predic.py` without training anything. It was trained on MMI descriptors
(Py-Feat 2.1.1, 205 clips, 6 classes) and reaches 82.18 % accuracy / 79.79 % UAR
under random 5-fold cross-validation, which is a sanity check, not a
subject-independent result. Six short clips recorded by the author are included
in [`examples/own_clips/`](examples/own_clips/) for a ready-to-run demo.

The checkpoint is distributed under **CC BY-NC 4.0** (non-commercial, with
attribution); the **code remains Apache-2.0**. No images, videos or AU tables
are included. See [`models/README.md`](models/README.md) for the model card,
limitations and required citations (MMI, Py-Feat).

### Converged source experts (2026-12)

CK+ and MMI were also retrained to convergence (30 epochs, early stopping on
UAR) with 4-block BiMamba: **CK+ 98.81 % / 0.9852 UAR** and **MMI 98.29 % /
0.9812 UAR**, versus 97.07/96.59 and 92.25/91.24 with the 10-epoch budget. The
gain is confounded with the epoch budget and the folds are not
subject-independent; see
[`docs/RESULTS.md`](docs/RESULTS.md#converged-source-training-2026-12). The two
checkpoints are in [`models/`](models/) under CC BY-NC 4.0.

### GRU-MHAP and longer context (2026-12)

A BiGRU with four-head attention pooling (`--backbone gru_mhap`, 179,206
parameters) reproduces the transfer-study source numbers: CK+ 97.99/0.9781 and
MMI 88.50/0.8713 in 30 epochs. On DFEW, the 32-frame/16-step version gives
59.84/45.86 against 60.20/46.14 for the 16/32 temporal baseline, so the
CK+/MMI gain at sequence 16 does not transfer. In the standard DFEW benchmark
(`w16/s32`, 10 fixed epochs), BiMamba at `interp 1` reaches 60.68/47.04 in
827 s (603,430 parameters); keeping only `cA4,cD3,cD1` gives 60.29/46.83 and
does not reduce wall-clock time. Interpolation is not free either: GRU-MHAP
gets 62.98/47.39 at `interp 1`, 61.84/47.26 at 2 and 60.27/46.32 at 4, while
BiMamba falls from 60.68 to 54.95 and 50.43. See
[`docs/INTERPOLATION.md`](docs/INTERPOLATION.md) and
[`docs/RESULTS.md`](docs/RESULTS.md#interpolation-factor-on-dfew-2026-12). Keeping only `cA4,cD3,cD1` cuts the input from
353 to 243 features without a loss, and a 32-frame window with 64 steps reaches
99.71/0.9963 on CK+ and 95.06/0.9428 on MMI. These comparisons use random,
overlapping folds and different sequence counts; see
[`docs/RESULTS.md`](docs/RESULTS.md#gru-mhap-band-selection-and-longer-context-2026-12).

## Computational cost and memory

The two feature axes produce the same 353 inputs, so the model, FLOPs and
inference cost are identical; the DWT adds ~35 ms per clip at preprocessing only
(measured on a 150-frame clip; see [`docs/RESULTS.md`](docs/RESULTS.md)).

Backbone cost on the reference machine (RTX 3080, 64 GB RAM):

| Backbone | Relative cost | Notes |
|---|---|---|
| GRU / GRU + attention | lightest | a DFEW 1x arm takes a few minutes |
| BiMamba | medium | compiled CUDA kernels; ~2.4 MB checkpoint |
| LSTM + attention | heaviest | sequential recurrence, CPU-bound data pipeline |

**LSTM + attention memory note.** On DFEW at `interp 4` the packed corpus is
397,352 sequences: the float32 cache is **17.9 GB on disk**, the training
process peaks at **~35 GB RSS**, and one 5-fold x 10-epoch arm takes about
50 minutes on this machine. The GPU is not the bottleneck (it sits around 35 %
utilisation); the per-batch Python/NumPy pipeline is. If you plan to run the LSTM
backbone on a 4x cache, use at least 32 GB of RAM and keep the sequence cache
enabled. At `interp 1` or `interp 2` the same backbone is much lighter.

The sequence cache lives under `--cache` in per-configuration subdirectories
(`axis-..._i..._w...`), so switching axis, interpolation or window never
overwrites another configuration.

## What is not included

- No datasets and no extracted CSVs. The only weight distributed is the
  small non-commercial demo checkpoint in `models/`; all other checkpoints
  stay out of the repository.
- No fine-tuning, ensemble or fusion code: this repository is deliberately a
  single-dataset toolkit.

## References

[1] W. Contreras-Higuera, L. C. Lanna, C. Ventura, "High-Fidelity Temporal
Modeling of Facial Expression: A Wavelet and LSTM Approach on Action Units
Sequences," in *International Workshop on Multimodal and Responsible Affective
Computing (MRAC)*. Association for Computing Machinery, 2025, pp. 137–145.
doi: [10.1145/3746270.3760236](https://doi.org/10.1145/3746270.3760236).

[2] W. Contreras-Higuera, "Cross-Dataset Temporal Ensembling of Bidirectional
Mamba Models for Subject-Independent Childhood Facial Emotion Recognition,"
manuscript, n.d.

## Licence

Code: **Apache-2.0** (see [`LICENSE`](LICENSE)).
The demo checkpoint `models/mmi_gru_temporal.pth` is **CC BY-NC 4.0**
(see [`models/LICENSE-CC-BY-NC-4.0.txt`](models/LICENSE-CC-BY-NC-4.0.txt));
the rest of the weights are not distributed.
