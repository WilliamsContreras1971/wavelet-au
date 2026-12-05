# Method

## 1. Descriptor trajectories

For each clip, Py-Feat produces one row per frame with 20 action units, gaze and
valence/arousal. The toolkit keeps the AU channels and, optionally, valence and
arousal: 22 channels in total.

## 2. Temporal resampling

`interpolate_akima` upsamples each channel by `--interp` (default 4) using local
Akima interpolation. Zeros are **not** treated as missing by default: in Py-Feat
output a zero AU intensity means "not active". Pass `--zeros-as-missing` to
reproduce the legacy behaviour in which zero detections are interpolated over.

## 3. Wavelet packing

For a window of `--window` frames (default 16):

```
for each channel c:
    coefficients = pywt.wavedec(window[:, c], wavelet="db1", level=4, mode=mode)
    # cA4, cD4, cD3, cD2, cD1 -> 1 + 1 + 2 + 4 + 8 = 16 coefficients
features = concatenate(coefficients of channel 0, channel 1, ...)
```

* `16 = 2^4`, so a four-level Haar DWT is critically sampled: no padding is
  needed and `waverec` reconstructs the window exactly.
* 22 channels × 16 coefficients = **352** features.
* One normalised timestamp is prepended to each step → **353** features.
* Ordering is channel-major (all 16 coefficients of AU01, then AU02, ...).
  `--axis none` flattens the raw window instead and yields the same 353 width,
  so it isolates the contribution of the wavelet itself.

`--mode` selects the boundary convention:

| Mode | Behaviour |
|---|---|
| `periodization` (default) | circular boundary, no artificial extension; exact reconstruction |
| `symmetric` | mirrors the edge before filtering |

`--bands` accepts a comma-separated subset of the bands returned by
`wavedec` (for level 4: `cA4,cD4,cD3,cD2,cD1`). Selection is only supported with
`axis='temporal'`; it changes the input width, so the cache and the model are
rebuilt for each selection.

`--axis channels` is the legacy transform used by older code: it applies the
DWT across the 22 channels of each frame, producing 384 features (385 with the
timestamp). It is kept only for comparison and is not recommended.

## 4. Sequences

Packed windows advance one frame at a time. Consecutive windows are grouped into
sequences of `--seq-len` steps (default 32) with `--stride` (default 8). The
result is a tensor `(n_sequences, 32, 353)`.

## 5. Classifier

Two backbones share the same input projection and the same four-layer MLP head
(96 → 128 → 64 → 32 → classes, LayerNorm + ReLU + dropout 0.3):

* **GRU** (default): bidirectional GRU, hidden 48 per direction, two layers,
  global mean pooling. Runs on CPU.
* **BiMamba**: four residual bidirectional Mamba blocks (`d_model=96`,
  `d_state=16`, `d_conv=4`, `expand=2`). Requires a CUDA build of PyTorch and
  the compiled `mamba-ssm` kernels.
* **GRU + multi-head attention pooling** (`--backbone gru_mhap`): the same
  bidirectional GRU, followed by a learned-query, four-head attention pooling
  block. It is the encoder used by the transfer study; 179,206 parameters with
  the default widths.
* **GRU + additive attention pooling** (`--backbone gru_attn`): the same bidirectional
  GRU as above, but the 32 steps are combined with a learned softmax weighting
  instead of a mean. Isolates attention pooling from the multi-head block.
* **LSTM + attention** (`--backbone lstm_attn`): the encoder of the earlier
  Wavelet-LSTM work, reimplemented in PyTorch. Input -> LSTM(128) -> post-norm
  self-attention block (4 heads, FFN 64) -> additive attention pooling -> the
  same four-layer head. The original Keras model ended in a single dense layer;
  the shared head is used here so that the three backbones differ only in the
  temporal encoder. It is the heaviest backbone: on DFEW at `interp 4`
  (397k sequences) the cache is 17.9 GB, training peaks at ~35 GB RSS and one
  5-fold arm takes ~50 min; the data pipeline, not the GPU, is the bottleneck.

## 6. Training and metrics

`train.py` runs a stratified k-fold (default 5) and then trains a final model on
100 % of the data for the mean number of best epochs. Reported metrics per fold
and as mean ± standard deviation:

* Accuracy.
* UAR — unweighted average recall (macro recall).
* Weighted F1.

WAR (weighted average recall) is identical to accuracy for single-label
classification and is therefore not reported separately.

The checkpoint stores the weights plus the full preprocessing and model
configuration, so `predict.py` cannot silently use a different feature
definition.

## 7. Known limitation: overlapping windows

Adjacent sequences share frames. A random sequence-level k-fold therefore leaks
temporal context and overestimates performance. Use `--group-col` with a
`subject` column for a grouped split whenever the number is meant to generalise.
This is a property of the evaluation protocol, not of the wavelet stage.
