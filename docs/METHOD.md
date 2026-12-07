# Method

## Pipeline

1. **Descriptor extraction.** Py-Feat (`Detectorv2`) returns 20 standard AUs,
   gaze and valence/arousal for each frame. The toolkit keeps the AUs and,
   optionally, valence and arousal: 22 channels in total.
2. **Temporal resampling.** Each channel is upsampled with Akima interpolation
   (`--interp 1/2/4`). Interpolation is applied after extraction, per channel.
3. **Windowing.** A sliding window of 16 frames, stride 8, is cut over the
   resampled trajectory.
4. **Wavelet.** A four-level Haar (`db1`) DWT is applied **along time** to each
   channel, with `periodization` boundaries:

   ```text
   cA4, cD4, cD3, cD2, cD1 -> 1 + 1 + 2 + 4 + 8 = 16 coefficients
   ```

5. **Packing.** 22 channels × 16 coefficients = **352** features; the normalised
   timestamp of the first frame is appended → **353** features per step.
6. **Sequence.** 32 consecutive steps (stride 8) form one sample.

## Two feature axes

| Axis | What it does | Width |
|---|---|---|
| `temporal` | Haar DWT along the 16 frames of each channel | 353 |
| `none` | Flattens the raw 16 × 22 window | 353 |

`none` is the compute-matched ablation of the wavelet: same model, same input
width, same cost. Use it whenever you want to know whether the transform is
helping on your corpus.

## Backbones

| Backbone | Encoder | Parameters | Device |
|---|---|---|---|
| `gru_mhap` | linear projection → bidirectional GRU (2 layers, 48 per direction) → LayerNorm → learned-query 4-head attention pooling → 4-layer MLP head | 179,206 | CPU or GPU |
| `bimamba` | linear projection → 4 residual BiMamba blocks (d_model 96, d_state 16, d_conv 4, expand 2) → attention pooling → MLP head | 603,430 | CUDA only |
| `lstm_attn` | single LSTM layer (128 units) → post-norm self-attention (4 heads, FFN 64) → additive attention pooling → MLP head | 357,956 | CPU or GPU |

GRU-MHAP is the efficient default. BiMamba is the GPU ceiling; the Mamba kernels
have no CPU fallback. `lstm_attn` is the encoder of the earlier Wavelet-LSTM
project (single layer, 128 units) and is kept for continuity; no weights are
distributed for it. That earlier study found 8x linear interpolation to work
best for the LSTM, while this toolkit defaults to Akima and exposes `--interp`.

## Training

- 5-fold cross-validation (random at sequence level by default; grouped when
  `--group-col` is given).
- Cross-entropy, AdamW (`lr 1e-4`, `weight_decay 0.05`), cosine annealing.
- Selection on UAR by default; `--fixed-epochs` disables early stopping.
- The final model is fitted on 100 % of the data for the mean best epoch.
- Checkpoints store the class list, input width, preprocessing and model config,
  so inference does not repeat any flag.
