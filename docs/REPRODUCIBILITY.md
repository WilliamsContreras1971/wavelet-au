# Reproducibility

This page collects the settings and commands needed to regenerate the published
results and checkpoints.

## Environment

- Ubuntu 24.04, NVIDIA RTX 3080 (10 GB), i9-12900K, 64 GB RAM.
- Python 3.9–3.11, PyTorch 2.1.2 (`cu121` for BiMamba, CPU build for GRU-MHAP).
- `mamba-ssm 2.2.2`, `causal-conv1d 1.3.0.post1` for the BiMamba backbone.
- Feature contract: 20 AUs + valence/arousal, Akima, window 16, stride 8,
  sequence 32, Haar `db1` level 4, `periodization` → 353 features per step.
- All entry points seed Python, NumPy and PyTorch (`--seed`, default 42).

## Minimal CPU reproduction

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-gru.txt
pytest -q
python demo_predic.py --model models/mmi_gru_mhap_temporal_353.pt \
    --data examples/own_clips
```

## DFEW: interpolation and backbone

The standard is `w16/s32`, stride 8, official folds, 10 fixed epochs and seed 42.
The cache key includes interpolation, window and sequence length, so each arm
builds its own subdirectory.

```bash
DATA=/path/to/DFEW_PyFeat
LABELS=runs/dfew_labels_folds.csv

# GRU-MHAP at 1x, 2x and 4x
for I in 1 2 4; do
  python train.py --data "$DATA" --labels "$LABELS" --fold-col fold \
      --cache runs/dfew --interp "$I" --window 16 --seq-len 32 --stride 8 \
      --backbone gru_mhap --folds 5 --fixed-epochs --epochs 10 \
      --out "runs/dfew_gru_mhap_i${I}"
done

# BiMamba at 1x (the supported BiMamba configuration)
python train.py --data "$DATA" --labels "$LABELS" --fold-col fold \
    --cache runs/dfew --interp 1 --window 16 --seq-len 32 --stride 8 \
    --backbone bimamba --folds 5 --fixed-epochs --epochs 10 \
    --out runs/dfew_bimamba_i1
```

For the raw-window ablation add `--axis none`.

## Legacy LSTM encoder

`lstm_attn` is kept for continuity with the earlier Wavelet-LSTM project. It is
a single LSTM layer (128 units), post-norm self-attention (4 heads, FFN 64),
additive pooling and the shared MLP head; no checkpoint is distributed.

```bash
python train.py --data /path/to/CK_PyFeat --labels /path/to/ckplus.csv \
    --cache runs/ck --interp 8 --backbone lstm_attn --lstm-units 128 \
    --folds 5 --epochs 30 --patience 7 --out runs/ck_lstm_attn
```

## CK+ and MMI source experts

```bash
# CK+ (repeat with the MMI paths and --out)
python train.py --data /path/to/CK_PyFeat --labels /path/to/ckplus.csv \
    --cache runs/ck --interp 4 --backbone bimamba --n-layers 4 \
    --folds 5 --epochs 30 --patience 7 --out runs/ck_bimamba4

# GRU-MHAP variant
python train.py --data /path/to/CK_PyFeat --labels /path/to/ckplus.csv \
    --cache runs/ck --interp 4 --backbone gru_mhap \
    --gru-layers 4 --folds 5 --epochs 30 --patience 7 --out runs/ck_gru_mhap4
```

The 30-epoch budget with early stopping is the converged protocol; the older
10-epoch numbers are archived in `docs/experiments/RESULTS_full_2026-12.md` and
are not comparable.

## Parameters and wall-clock

For every run report:

- **Parameters**: `sum(p.numel() for p in model.parameters())` (also written to
  `metrics.json` and the results CSV).
- **Cache time**: wall-clock of `train.py --prepare-only`, measured separately.
- **Training time**: wall-clock of the full 5-fold run with `--fixed-epochs`.
  Report the GPU and the number of sequences next to it.

```bash
t0=$(date +%s)
python train.py ... --prepare-only --out runs/prep
echo "cache_seconds=$(( $(date +%s) - t0 ))"

t0=$(date +%s)
python train.py ... --backbone gru_mhap --folds 5 --fixed-epochs --epochs 10
echo "train_seconds=$(( $(date +%s) - t0 ))"
```

The data loader is CPU-bound, so wall-clock times are not portable across
machines. The DFEW 4x cache has 397,352 sequences; use at least 32 GB of RAM if
you build it.
