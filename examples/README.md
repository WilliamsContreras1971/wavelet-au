# Examples

`make_synthetic.py` generates descriptor tables with random AUs, gaze and
valence/arousal, plus a `labels.csv`. It needs no dataset and is the recommended
way to try `train.py`, `predict.py` and `demo_predic.py`.

Do **not** commit real descriptor CSVs here. The `.gitignore` excludes
`examples/*.csv` on purpose: extracted AU/VA tables are derivatives of the
original corpora and may not be redistributed. Keep your test clips outside the
repository, or generate them with the synthetic script.

```bash
python examples/make_synthetic.py --out data/synthetic
```
