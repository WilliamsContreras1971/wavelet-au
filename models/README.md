# Published checkpoints

Small, non-commercial checkpoints for inference and transfer experiments. They
contain **only weights and metadata**; no dataset images, videos or descriptor
tables are distributed with them.

## Files

| File | Corpus | Backbone | Parameters | Size | Accuracy | UAR | SHA-256 |
|---|---|---|---|---|---|---|---|
| `mmi_gru_temporal.pth` | MMI | BiGRU, 2 layers | 141,670 | 562 KB | 82.18 | 79.79 | `dfcb9862…56ddb8` |
| `ckplus_bimamba4_temporal_353.pt` | CK+ | BiMamba, 4 blocks | 603,430 | 2.4 MB | 98.81 | 98.52 | `45686306…7edccb` |
| `mmi_bimamba4_temporal_353.pt` | MMI | BiMamba, 4 blocks | 603,430 | 2.4 MB | 98.29 | 98.12 | `a06a7eda…ac1b52` |

Full checksums:

```text
dfcb98623cc33c9ce8ee6426d4ff51ad91e689265d0f0cc49f102f121156ddb8  mmi_gru_temporal.pth
456863063792c144bfd8876c086edf8338ecd20f40262736e99681cf717edccb  ckplus_bimamba4_temporal_353.pt
a06a7edaf0cb7cb27666fa5a4f1aca60b4c20cd2a2f171a4078c6672b2ac1b52  mmi_bimamba4_temporal_353.pt
```

## Common preprocessing

All three use the same feature contract:

| Field | Value |
|---|---|
| Input | 353 features per step (`22 channels × 16 Haar coefficients + timestamp`) |
| Window / sequence | 16 frames / 32 steps / stride 8 |
| Wavelet | Haar (`db1`), level 4, `periodization`, temporal per-AU axis |
| Interpolation | Akima, 4x |
| Classes | Anger, Disgust, Fear, Happiness, Sadness, Surprise |

The checkpoints are self-describing: `predict.py` and `demo_predic.py` read the
window, interpolation factor and class list from the metadata.

## What each one is for

### `mmi_gru_temporal.pth` — CPU demo

Bidirectional GRU trained on MMI descriptors (Py-Feat 2.1.1, 205 clips), 10
fixed epochs. It runs on CPU and is the checkpoint used by the README demo.
Metrics come from a random clip-level 5-fold; they are a sanity check, not a
subject-independent result.

### `ckplus_bimamba4_temporal_353.pt` — CK+ source expert

BiMamba with four blocks trained on CK+ descriptors (3,789 sequences), 30-epoch
budget with early stopping on UAR; the five folds selected epochs
27, 18, 19, 26, 21 and the final model was trained for 22 epochs. Accuracy
98.81 %, UAR 98.52 %. **Requires CUDA** (the Mamba kernels have no CPU fallback).

### `mmi_bimamba4_temporal_353.pt` — MMI source expert

Same architecture and budget on MMI (7,946 sequences); selected epochs
24, 28, 24, 27, 27, final model 26 epochs. Accuracy 98.29 %, UAR 98.12 %.
**Requires CUDA.**

## What the metrics mean

The source metrics use **random, overlapping sequence folds**, not
subject-independent splits: they are inflated and are not comparable to the
LIRIS-CSE transfer results. The 10-epoch numbers in `docs/RESULTS.md` are a
separate budget ablation; do not mix the two columns.

The BiMamba experts were produced by the companion `wavelet-au-transfer`
experiment, which imports this repository's `core.py`. The equivalent training
commands for this repository are in
[`docs/REPRODUCIBILITY.md`](../docs/REPRODUCIBILITY.md).

## Licensing

- **Model weights: [CC BY-NC 4.0](LICENSE-CC-BY-NC-4.0.txt)**. Share and adapt
  for non-commercial purposes with attribution.
- **Code: Apache-2.0** (repository `LICENSE`).
- **Data: not included.** Use of anything derived from MMI or CK+ remains subject
  to the terms obtained from their providers.

Attribution when reusing the weights:

> Wavelet-AU checkpoints, Williams Contreras-Higuera, licensed CC BY-NC 4.0.
> Trained on MMI and CK+ descriptors extracted with Py-Feat 2.1.1. No dataset
> images or descriptor tables are included.

## Loading

```python
from core import load_checkpoint, metadata_to_configs, build_model

state, meta = load_checkpoint("models/ckplus_bimamba4_temporal_353.pt")
preprocess, model_config = metadata_to_configs(meta)
model = build_model(meta["input_dim"], len(meta["classes"]), model_config)
model.load_state_dict(state)
```

```bash
# CPU demo
python demo_predic.py --model models/mmi_gru_temporal.pth --data examples/own_clips

# Source expert (needs CUDA)
python predict.py --model models/mmi_bimamba4_temporal_353.pt --data /path/to/csvs \
    --out predictions.csv
```

## Citation

- M. Pantic, M. Valstar, R. Rademaker, L. Maat, *Web-based database for facial
  expression analysis*, ICME 2005, doi:10.1109/ICME.2005.1521424.
- P. Lucey et al., *The Extended Cohn-Kanade Dataset (CK+): A complete dataset
  for action unit and emotion-specified expression*, CVPRW 2010,
  doi:10.1109/CVPRW.2010.5543262.
- J. H. Cheong, E. Jolly, T. Xie, S. Byrne, L. J. Chang, *Py-Feat: Python facial
  expression analysis toolbox*, Affective Science 4 (2023) 781–796,
  doi:10.1007/s42761-023-00191-4.
- The repository `CITATION.cff`.
