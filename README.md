# Wavelet-AU

**Temporal wavelet features for facial Action Unit (AU) and valence/arousal (VA) sequences.**

[![License: Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)
[![Python 3.11](https://img.shields.io/badge/python-3.11-3776AB.svg)](https://www.python.org/)
[![PyTorch 2.1.2](https://img.shields.io/badge/PyTorch-2.1.2-EE4C2C.svg)](https://pytorch.org/)
[![tests](https://github.com/WilliamsContreras1971/wavelet-au/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/WilliamsContreras1971/wavelet-au/actions/workflows/tests.yml)

<p align="center">
  <img src="https://github.com/user-attachments/assets/96ea35e4-062c-494e-a8b6-254dac84eaf0" width="520" alt="Wavelet-AU: four-level Haar DWT along time over AU and valence/arousal trajectories">
</p>

A compact toolkit to **turn AU/VA trajectories into multiresolution temporal
features**, train a sequence classifier, and predict emotions from short clips.
It is deliberately small: two feature axes, two supported backbones, one data contract. The LSTM+attention encoder from the earlier project is kept for continuity, without published weights.

- **Temporal Haar DWT** per AU channel over a 16-frame window → 353 features.
- **Two axes**: `temporal` (wavelet) and `none` (raw window, the ablation).
- **Backbones**: `gru_mhap` (efficient, CPU/GPU) and `bimamba` (GPU); `lstm_attn` is kept as the legacy encoder.
- **Self-describing checkpoints**: preprocessing and classes travel with the `.pt`.
- **Py-Feat extractor** included for videos.

## What it does

| Question | What the toolkit gives you |
|---|---|
| Does the temporal wavelet help? | A compute-matched `temporal` vs `none` switch |
| How much context? | `--window` (16/32) and `--seq-len` (32/64) |
| Which encoder? | GRU-MHAP for efficiency; BiMamba for the GPU ceiling; LSTM+attention for continuity with the earlier project |
| Can I use it on my videos? | `extract.py` → CSV → `train.py` → `predict.py` |
| Can I try it without data? | A CPU demo with the author's own clips |

## Try it

CPU only, no dataset download: install the minimal environment and run the
published GRU-MHAP checkpoint on the author's own example clips.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-gru.txt

python demo_predic.py --model models/mmi_gru_mhap_temporal_353.pt --data examples/own_clips
```

Expected output (one block per clip):

```text
happiness.csv | 37 sequences | Happiness (0.705)
  Anger 0.005 · Disgust 0.008 · Fear 0.157 · Sadness 0.007 · Surprise 0.117
```

## How it works

Training and inference share the same preprocessing: Py-Feat extracts the Action
Units and valence/arousal, the trajectory is upsampled with Akima
interpolation, and the Haar DWT turns each 16-frame window into 16 coefficients
per channel. Only the last step differs.

```text
TRAINING
  video dataset -> AU + V-A extraction (Py-Feat) -> Akima upscale
                -> Haar DWT, 16-frame windows -> train / validate
                -> GRU-MHAP, BiMamba or LSTM+attention -> model.pt

INFERENCE
  subject video -> AU + V-A extraction (Py-Feat) -> Akima upscale
                -> Haar DWT, 16-frame windows -> model.pt -> emotion
```

The checkpoint is self-describing: `predict.py` and `demo_predic.py` read the
window, interpolation factor and class list from its metadata, so there are no
flags to repeat and no configuration to keep in sync.

## Design choices

| Decision | Default | What to know |
|---|---|---|
| Feature axis | `temporal` | Compare with `--axis none`; the gain is corpus- and encoder-dependent |
| Window | 16 frames | `16 = 2^4`, so the 4-level Haar transform is exact |
| Sequence | 32 steps | `64` helps when clips are long enough; it reduces the number of sequences |
| Stride | 8 | Keep it fixed when comparing window or sequence length |
| Interpolation | 4x for short clips; validate 1x on large corpora | On DFEW, 1x is best and cheapest; upsampling is not free |
| Backbone | `gru_mhap` | CPU/GPU, 179k parameters; `bimamba` needs CUDA and 603k parameters; `lstm_attn` is the legacy single-layer LSTM (no weights distributed) |

The recommended default is `w16/s32`, stride 8, `gru_mhap`. Use `bimamba` when a
GPU is available and you want the accuracy ceiling; use `--axis none` whenever
you need to know whether the wavelet is actually helping.

## Train your own model

```bash
python train.py --data your_folder --labels labels.csv --backbone gru_mhap --out runs/mine
python predict.py --model runs/mine/model.pt --data your_folder --out predictions.csv
```

`train.py` runs 5-fold cross-validation and then fits a final model on 100 % of
the data. Use `--axis none` for the raw-window ablation, and `--group-col
subject` when the label file has a subject column.

## Results at a glance

All rows use the temporal representation, 353 features, `w16/s32`, stride 8.
Full protocols and caveats are in [`docs/RESULTS.md`](docs/RESULTS.md).

**DFEW** (official 5-fold, 11,697 clips):

| Configuration | Accuracy | UAR | Budget |
|---|---|---|---|
| GRU-MHAP, `interp 1` | **62.98** | **47.39** | 10 fixed epochs |
| BiMamba-4, `interp 1` | 60.68 | 47.04 | 10 fixed epochs |
| GRU-MHAP, `interp 2` | 61.84 | 47.26 | 10 fixed epochs |
| GRU-MHAP, `interp 4` | 60.27 | 46.32 | 10 fixed epochs |
| Temporal vs raw, 6 seeds | 60.65 vs 59.80 | 46.97 vs 46.02 | 10 fixed epochs |

**CK+ and MMI** (random sequence 5-fold; inflated, not subject-independent):

| Backbone | CK+ Acc / UAR | MMI Acc / UAR |
|---|---|---|
| BiMamba-4, converged | **98.81 / 98.52** | **98.29 / 98.12** |
| GRU-MHAP-4 | 97.60 / 97.20 | 86.81 / 85.45 |

The wavelet effect is real but small and not universal: it is clearest on DFEW
with a GRU, weaker with BiMamba, and absent on near-ceiling CK+/MMI. This repo
is a toolkit for measuring that, not a claim of a universal win.

## Models

| File | Corpus | Backbone | Classes | Params | Licence |
|---|---|---|---|---|---|
| `mmi_gru_mhap_temporal_353.pt` | MMI | GRU-MHAP | 6 | 179,206 | CC BY-NC 4.0 |
| `dfew_gru_mhap_i1_temporal_353.pt` | DFEW | GRU-MHAP | 7 | 179,239 | CC BY-NC 4.0 |
| `ckplus_bimamba4_temporal_353.pt` | CK+ | BiMamba-4 | 6 | 603,430 | CC BY-NC 4.0 |
| `mmi_bimamba4_temporal_353.pt` | MMI | BiMamba-4 | 6 | 603,430 | CC BY-NC 4.0 |

See [`models/README.md`](models/README.md) for metrics, checksums and loading.
No dataset images or descriptor tables are distributed. No LSTM checkpoint is included; the encoder is kept for continuity with the earlier project.

## Repository layout

```text
wavelet-au/
├── core.py              # features, dataset, models, metrics, checkpointing
├── train.py             # CSV folder + labels -> model.pt + metrics.json
├── predict.py           # model.pt + CSV folder -> predictions.csv
├── demo_predic.py       # compact, human-readable predictions
├── extract.py           # Py-Feat extractor with main-face filtering
├── models/              # published checkpoints + model card
├── examples/            # synthetic generator + own example clips
├── results/             # raw result tables
├── tests/               # wavelet correctness, shapes, models, metrics
└── docs/                # method, data contract, results, reproducibility
```

## Installation

### Minimal CPU setup (GRU-MHAP, demos)

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-gru.txt
```

That file pins a CPU build of PyTorch plus the runtime libraries. It does **not**
install `mamba-ssm`, so the BiMamba backbone stays unavailable; everything else
(GRU-MHAP, `predict.py`, `demo_predic.py`, the tests) works.

### Full setup (BiMamba)

For the BiMamba backbone you need a CUDA build of PyTorch and the compiled
Mamba kernels:

```bash
pip install torch==2.1.2 torchvision==0.16.2 torchaudio==2.1.2 \
    --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
pip install causal-conv1d==1.3.0.post1 mamba-ssm==2.2.2
```

### Extraction

```bash
pip install -r requirements-extraction.txt
```

## Data contract

`--data` is a directory containing one CSV per clip, anywhere below it.
Each CSV needs one row per frame and columns named `AU*` (at least one,
ideally the 20 standard AUs), plus optional `valence` / `arousal`:

```text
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
    --backbone gru_mhap --out runs/demo

# 3. Predict
python predict.py --model runs/demo/model.pth --data data/synthetic \
    --out runs/demo/predictions.csv

# 3b. Compact demo output (one block per file)
python demo_predic.py --model runs/demo/model.pth \
    --data data/synthetic/happiness_000.csv

# 3c. Try the published checkpoint on the author's own example clips
python demo_predic.py --model models/mmi_gru_mhap_temporal_353.pt \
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
| `--axis` | `temporal` | DWT per channel along time; `none` is the raw window |

With `--axis temporal`, each channel yields `1 + 1 + 2 + 4 + 8 = 16`
coefficients; 22 channels → 352; plus one normalised timestamp → **353**.
`--axis none` flattens the raw 16 × 22 window and also gives 353 features, which
makes it a fair ablation of the wavelet itself.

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

WAR (weighted average recall) is identical to accuracy for single-label
classification, so it is not reported separately.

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

## Computational cost and memory

The two feature axes produce the same 353 inputs, so the model and inference cost
are identical; the DWT adds ~35 ms per clip at preprocessing only.

| Backbone | Parameters | Relative cost | Notes |
|---|---|---|---|
| GRU-MHAP | 179,206 | light | CPU or GPU; the default |
| BiMamba-4 | 603,430 | medium | compiled CUDA kernels |
| LSTM+attention (legacy) | 357,956 | heavy | single LSTM layer + 4-head self-attention; no published checkpoint |

The sequence cache lives under `--cache` in per-configuration subdirectories
(`axis-..._i..._w...`), so switching axis, interpolation or window never
overwrites another configuration.

## What is not included

- No datasets and no extracted CSVs. The checkpoints in `models/` are the only
  distributed weights; everything else must be regenerated.
- No fine-tuning, ensemble or fusion code: this repository is deliberately a
  single-dataset toolkit.

## Dataset sources

DFEW, CK+, MMI and LIRIS-CSE are cited in
[`docs/DATASETS.md`](docs/DATASETS.md). The LIRIS-CSE identifier table is in the
companion `liris-temporal` repository. No corpus is redistributed here.

## References

[1] W. Contreras-Higuera, L. C. Lanna, C. Ventura, "High-Fidelity Temporal
Modeling of Facial Expression: A Wavelet and LSTM Approach on Action Units
Sequences," in *International Workshop on Multimodal and Responsible Affective
Computing (MRAC)*. Association for Computing Machinery, 2025, pp. 137–145.
doi: [10.1145/3746270.3760236](https://doi.org/10.1145/3746270.3760236).

[2] X. Jiang et al., "DFEW: A Large-Scale Database for Recognizing Dynamic
Facial Expressions in the Wild," ACM Multimedia 2020,
doi: [10.1145/3394171.3413620](https://doi.org/10.1145/3394171.3413620).

## Licence

Code: **Apache-2.0** (see [`LICENSE`](LICENSE)).
The checkpoints in `models/` are **CC BY-NC 4.0** (see
[`models/LICENSE-CC-BY-NC-4.0.txt`](models/LICENSE-CC-BY-NC-4.0.txt)).
No dataset is redistributed.
