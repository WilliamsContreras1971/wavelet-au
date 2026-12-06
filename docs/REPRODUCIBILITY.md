# Reproducibility

This page collects the settings and commands needed to regenerate the results
that are published in `docs/RESULTS.md` and the checkpoints in `models/`.

## Environment

- Ubuntu 24.04, NVIDIA RTX 3080 (10 GB), i9-12900K, 64 GB RAM.
- Python 3.9–3.11, PyTorch 2.1.2 (`cu121` for BiMamba, CPU build for GRU).
- `mamba-ssm 2.2.2`, `causal-conv1d 1.3.0.post1` for the BiMamba backbone.
- Feature contract: 20 AUs + valence/arousal, Akima 4x, window 16, stride 8,
  sequence 32, Haar `db1` level 4, `periodization`, temporal per-AU axis → 353
  features per step.
- All entry points seed Python, NumPy and PyTorch (`--seed`, default 42).

## Minimal CPU reproduction (GRU)

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-gru.txt
pytest -q
python demo_predic.py --model models/mmi_gru_temporal.pth --data examples/own_clips
```

## Converged source experts (2026-12)

These commands rebuild the CK+ and MMI caches and train the 4-block BiMamba
experts with a 30-epoch budget and early stopping on UAR. They are the
`wavelet-au` equivalents of the companion pipeline that produced the published
checkpoints; the reported values are 98.81/0.9852 (CK+) and 98.29/0.9812 (MMI).

```bash
# CK+
python train.py \
    --data /path/to/CK_PyFeat \
    --labels /path/to/ckplus_emotions_metadata.csv \
    --cache runs/ck_f353 --interp 4 --prepare-only --out runs/ck_prepare

python train.py \
    --data /path/to/CK_PyFeat \
    --labels /path/to/ckplus_emotions_metadata.csv \
    --cache runs/ck_f353 --interp 4 \
    --backbone bimamba --n-layers 4 --folds 5 --epochs 30 --patience 7 \
    --out runs/ck_f353_bimamba4

# MMI (same flags, MMI paths)
python train.py \
    --data /path/to/MMI_PyFeat \
    --labels /path/to/mmi_emotions_metadata.csv \
    --cache runs/mmi_f353 --interp 4 --prepare-only --out runs/mmi_prepare

python train.py \
    --data /path/to/MMI_PyFeat \
    --labels /path/to/mmi_emotions_metadata.csv \
    --cache runs/mmi_f353 --interp 4 \
    --backbone bimamba --n-layers 4 --folds 5 --epochs 30 --patience 7 \
    --out runs/mmi_f353_bimamba4
```

The defaults already match the reported recipe (`lr 1e-4`, `weight_decay 0.05`,
batch 32, augmentation on, UAR monitor, patience 7). The cache lives in a
per-configuration subdirectory, so `--interp 4` must be repeated at training
time. Expect small differences from seed noise rather than a different protocol.

## GRU-MHAP, bands and longer context (2026-12)

```bash
# GRU-MHAP source expert (2 layers, 179,206 parameters)
python train.py --data /path/to/CK_PyFeat --labels /path/to/ckplus.csv \
    --cache runs/ck_mhap --interp 4 --backbone gru_mhap --folds 5 \
    --epochs 30 --patience 7 --out runs/ck_gru_mhap

# Keep only three bands (243 features)
python train.py --data /path/to/CK_PyFeat --labels /path/to/ckplus.csv \
    --cache runs/ck_mhap --interp 4 --bands cA4,cD3,cD1 \
    --backbone gru_mhap --folds 5 --epochs 30 --patience 7 \
    --out runs/ck_gru_mhap_A4D3D1

# Longer context: 32-frame window (705 features) and 64 steps
python train.py --data /path/to/MMI_PyFeat --labels /path/to/mmi.csv \
    --cache runs/mmi_mhap --interp 4 --window 32 --seq-len 64 \
    --backbone gru_mhap --folds 5 --epochs 30 --patience 7 \
    --out runs/mmi_gru_mhap_w32s64
```

The cache key includes window, sequence length and band selection, so each
configuration builds its own subdirectory. The number of sequences changes with
these settings; report it alongside accuracy and UAR.

## Parameters and wall-clock benchmark

For every standard run report:

- **Parameters**: `sum(p.numel() for p in model.parameters())`; the value is also
  written to `metrics.json` under `model` and for the BiMamba/GRU-MHAP arms in
  the results CSV.
- **Cache time**: wall-clock of `train.py --prepare-only`, measured separately.
- **Training time**: wall-clock of the full 5-fold run with `--fixed-epochs`.
  Report the GPU and the number of sequences next to it; the DFEW cache has
  397,352 sequences at `interp 4`, so timings are not portable across machines.

```bash
t0=$(date +%s)
python train.py ... --prepare-only --out runs/prep
echo "cache_seconds=$(( $(date +%s) - t0 ))"

t0=$(date +%s)
python train.py ... --backbone gru_mhap --folds 5 --fixed-epochs --epochs 10
echo "train_seconds=$(( $(date +%s) - t0 ))"
```

The standard DFEW protocol is `w16/s32`, `stride 8`, `interp 4`, official folds,
10 fixed epochs and seed 42. The 3-band arm adds `--bands cA4,cD3,cD1`; the cache
and feature width change, so it is timed separately.

## DFEW and LIRIS ablations

The DFEW official-fold runs and the LIRIS pilot commands are documented in
[`docs/RESULTS.md`](RESULTS.md) and in the repository README. The DFEW cache is
large (17.9 GB at `interp 4`), so build it once with `--prepare-only` and reuse it
across arms; the cache key includes axis, interpolation and window.

## Hardware and timing notes

- LSTM + attention on the DFEW 4x cache peaks at ~35 GB RSS; use at least 32 GB
  of RAM. BiMamba needs CUDA; GRU and GRU+attention run on CPU.
- Descriptor extraction with Py-Feat is the dominant offline cost (~2.2 s per
  video in the manuscript benchmark); the wavelet packing adds ~35 ms per clip.
