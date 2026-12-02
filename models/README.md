# Pretrained demo model: `mmi_gru_temporal.pth`

Small GRU checkpoint for trying `demo_predic.py` without training anything. It is
a **demonstration artefact**, not a benchmark result.

## File

| Field | Value |
|---|---|
| File | `mmi_gru_temporal.pth` |
| Size | 562 KB |
| Parameters | 141,670 |
| SHA-256 | `dfcb98623cc33c9ce8ee6426d4ff51ad91e689265d0f0cc49f102f121156ddb8` |
| Checkpoint format | `{"state_dict": ..., "metadata": ...}` written by `train.py` |

## Architecture

| Field | Value |
|---|---|
| Backbone | bidirectional GRU, 2 layers, 48 units per direction |
| Input | 353 features per step (`22 channels × 16 Haar coefficients + timestamp`) |
| Sequence | window 16 frames, 32 steps, stride 8 |
| Wavelet | Haar (`db1`), level 4, `periodization`, temporal per-AU axis |
| Classes | Anger, Disgust, Fear, Happiness, Sadness, Surprise |

## Training data and protocol

- Descriptors: **MMI Facial Expression Database**, 205 clips, 6 classes.
- Extractor: **Py-Feat 2.1.1**, `Detectorv2` (20 standard AUs + gaze +
  valence/arousal).
- Descriptor exports: 30 fps tables, upsampled 4x with Akima interpolation
  (effective 120 fps).
- Protocol: random clip-level 5-fold, seed 42, 10 fixed epochs, batch 32.
- Reported cross-validation (not subject-independent):
  accuracy **82.18 ± 1.11 %**, UAR **79.79 ± 1.47 %**, weighted F1
  **81.83 ± 1.20 %**.

These numbers are a sanity check, not a result comparable to the paper tables:
the folds are random and the data are acted adult expressions.

## Intended use

Academic demonstration of the preprocessing + inference pipeline, and a starting
point for transfer experiments. Non-commercial only.

**Out of scope:** commercial products, surveillance, identity or demographic
inference, clinical or educational decisions about people, and any use on
children's data without the corresponding ethics approval.

## Licensing

- **Model weights: [CC BY-NC 4.0](../models/LICENSE-CC-BY-NC-4.0.txt)**. You may
  share and adapt them for non-commercial purposes with attribution.
- **Code: Apache-2.0** (see the repository `LICENSE`).
- **Data: not included.** The checkpoint is the only artefact here; no MMI
  images, videos, frames or AU tables are distributed. Use of anything derived
  from MMI remains subject to the MMI terms obtained from its providers.

Attribution when reusing the weights:

> Wavelet-AU demo model (`mmi_gru_temporal.pth`), Williams Contreras-Higuera,
> licensed CC BY-NC 4.0. Trained on MMI descriptors extracted with Py-Feat
> 2.1.1. No MMI data are included.

## Citation

If you use this checkpoint, cite the repository and the sources of the training
data and descriptors:

- M. Pantic, M. Valstar, R. Rademaker, L. Maat, *Web-based database for facial
  expression analysis*, ICME 2005, doi:10.1109/ICME.2005.1521424.
- J. H. Cheong, E. Jolly, T. Xie, S. Byrne, L. J. Chang, *Py-Feat: Python facial
  expression analysis toolbox*, Affective Science 4 (2023) 781–796,
  doi:10.1007/s42761-023-00191-4.
- The repository `CITATION.cff`.

## Loading it

```python
from core import load_checkpoint, metadata_to_configs, build_model

state, meta = load_checkpoint("models/mmi_gru_temporal.pth")
preprocess, model_config = metadata_to_configs(meta)
model = build_model(meta["input_dim"], len(meta["classes"]), model_config)
model.load_state_dict(state)
```

```bash
python demo_predic.py --model models/mmi_gru_temporal.pth \
    --data /path/to/your_descriptor.csv
```

Do not ship MMI descriptor samples with the demo; use your own recordings or
synthetic data.
