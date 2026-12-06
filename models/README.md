# Published checkpoints

Small, non-commercial checkpoints for inference and for the source experiments.
They contain **only weights and metadata**; no dataset images, videos or
descriptor tables are distributed with them.

## Files

| File | Corpus | Backbone | Classes | Parameters | Accuracy | UAR | SHA-256 |
|---|---|---|---|---|---|---|---|
| `mmi_gru_mhap_temporal_353.pt` | MMI | GRU-MHAP | 6 | 179,206 | 88.50 | 87.13 | `011d93cc…47bc1` |
| `dfew_gru_mhap_i1_temporal_353.pt` | DFEW | GRU-MHAP | 7 | 179,239 | 62.98 | 47.39 | `2b762ad…d0d9a` |
| `ckplus_bimamba4_temporal_353.pt` | CK+ | BiMamba, 4 blocks | 6 | 603,430 | 98.81 | 98.52 | `45686306…7edccb` |
| `mmi_bimamba4_temporal_353.pt` | MMI | BiMamba, 4 blocks | 6 | 603,430 | 98.29 | 98.12 | `a06a7eda…ac1b52` |

Full checksums:

```text
011d93cc00e0f5711efb8e032a6ac34b375ba11020a82e4fffabff8933647bc1  mmi_gru_mhap_temporal_353.pt
2b762adbd5aed22f474aab790f1a5451ac7e6b9b0455fabe39e56f945c0d0d9a  dfew_gru_mhap_i1_temporal_353.pt
456863063792c144bfd8876c086edf8338ecd20f40262736e99681cf717edccb  ckplus_bimamba4_temporal_353.pt
a06a7edaf0cb7cb27666fa5a4f1aca60b4c20cd2a2f171a4078c6672b2ac1b52  mmi_bimamba4_temporal_353.pt
```

## Common preprocessing

| Field | Value |
|---|---|
| Input | 353 features per step (`22 channels × 16 Haar coefficients + timestamp`) |
| Window / sequence | 16 frames / 32 steps / stride 8 |
| Wavelet | Haar (`db1`), level 4, `periodization`, temporal per-AU axis |
| Interpolation | Akima, 4x for MMI/CK+; 1x for the DFEW checkpoint |
| Classes | 6 for CK+/MMI; 7 for DFEW |

The checkpoints are self-describing: `predict.py` and `demo_predic.py` read the
window, interpolation factor and class list from the metadata.

## What each one is for

### `mmi_gru_mhap_temporal_353.pt` — CPU demo

Bidirectional GRU with four-head attention pooling, trained on MMI descriptors
(Py-Feat 2.1.1, 205 clips), 30-epoch budget with early stopping. It runs on CPU
and is the checkpoint used by the README demo. Metrics come from a random
clip-level 5-fold; they are a sanity check, not a subject-independent result.

### `dfew_gru_mhap_i1_temporal_353.pt` — DFEW expert

Same encoder trained on DFEW at `interp 1` (57,600 sequences), official 5-fold
split, 10 fixed epochs. Accuracy 62.98 %, UAR 47.39 %; it is the best DFEW row in
`docs/RESULTS.md`. The 7 classes are Anger, Disgust, Fear, Happiness, Neutral,
Sadness and Surprise.

### `ckplus_bimamba4_temporal_353.pt` — CK+ source expert

BiMamba with four blocks trained on CK+ descriptors (3,789 sequences), 30-epoch
budget with early stopping on UAR; final model 22 epochs. **Requires CUDA.**

### `mmi_bimamba4_temporal_353.pt` — MMI source expert

Same architecture and budget on MMI (7,946 sequences); final model 26 epochs.
**Requires CUDA.**

## What the metrics mean

The CK+/MMI source metrics use **random, overlapping sequence folds**, not
subject-independent splits: they are inflated and are not comparable to a
held-out transfer result. The DFEW metrics use the official 5-fold split but a
single seed and 10 fixed epochs; see `docs/RESULTS.md` for the protocol.

## Licensing

- **Model weights: [CC BY-NC 4.0](LICENSE-CC-BY-NC-4.0.txt)**. Share and adapt
  for non-commercial purposes with attribution.
- **Code: Apache-2.0** (repository `LICENSE`).
- **Data: not included.** Use of anything derived from MMI, CK+ or DFEW remains
  subject to the terms obtained from their providers.

Attribution when reusing the weights:

> Wavelet-AU checkpoints, Williams Contreras-Higuera, licensed CC BY-NC 4.0.
> Trained on MMI, CK+ and DFEW descriptors extracted with Py-Feat 2.1.1. No
> dataset images or descriptor tables are included.

## Loading

```python
from core import load_checkpoint, metadata_to_configs, build_model

state, meta = load_checkpoint("models/dfew_gru_mhap_i1_temporal_353.pt")
preprocess, model_config = metadata_to_configs(meta)
model = build_model(meta["input_dim"], len(meta["classes"]), model_config)
model.load_state_dict(state)
```

```bash
# CPU demo
python demo_predic.py --model models/mmi_gru_mhap_temporal_353.pt --data examples/own_clips

# GPU expert
python predict.py --model models/mmi_bimamba4_temporal_353.pt --data /path/to/csvs \
    --out predictions.csv
```

## Citation

- M. Pantic, M. Valstar, R. Rademaker, L. Maat, *Web-based database for facial
  expression analysis*, ICME 2005, doi:10.1109/ICME.2005.1521424.
- P. Lucey et al., *The Extended Cohn-Kanade Dataset (CK+): A complete dataset
  for action unit and emotion-specified expression*, CVPRW 2010,
  doi:10.1109/CVPRW.2010.5543262.
- X. Jiang et al., *DFEW: A Large-Scale Database for Recognizing Dynamic Facial
  Expressions in the Wild*, ACM Multimedia 2020,
  doi:10.1145/3394171.3413620.
- J. H. Cheong, E. Jolly, T. Xie, S. Byrne, L. J. Chang, *Py-Feat: Python facial
  expression analysis toolbox*, Affective Science 4 (2023) 781–796,
  doi:10.1007/s42761-023-00191-4.
- The repository `CITATION.cff`.
