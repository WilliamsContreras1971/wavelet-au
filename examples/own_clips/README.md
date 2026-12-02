# Own example clips

Six short clips recorded by the repository author, published here as descriptor
tables so that `demo_predic.py` can be tried without downloading a dataset.

## What is here

| File | Was | Rows | Sequences (window 16, stride 8, seq 32) |
|---|---|---|---|
| `anger.csv` | `3.csv` | 49 | 18 |
| `disgust.csv` | `2.csv` | 25 | 6 |
| `fear.csv` | `4.csv` | 28 | 8 |
| `happiness.csv` | `5.csv` | 86 | 37 |
| `surprise_1.csv` | `1.csv` | 82 | 35 |
| `surprise_2.csv` | `6.csv` | 26 | 7 |

File names follow the intended emotion of each clip; `surprise_1` and
`surprise_2` are two different surprise clips.

Each CSV contains the standard Py-Feat `Detectorv2` descriptor columns
(20 AUs, gaze pitch/yaw/angle, valence and arousal) and one row per frame.
There are **no images, no videos, no names and no subject identifiers** in this
folder. The face is the author's own; no third-party participants are included.

## Consent and licence

The author recorded these clips and consents to their publication as descriptor
tables under the **Creative Commons Attribution-NonCommercial 4.0 International
(CC BY-NC 4.0)** licence. The full legal code is in [`LICENSE`](LICENSE).

Attribution:

> Example AU/VA descriptors recorded by Williams Contreras-Higuera, licensed
> CC BY-NC 4.0. Extracted with Py-Feat 2.1.1 (`Detectorv2`).

## Usage

```bash
python demo_predic.py --model models/mmi_gru_temporal.pth \
    --data examples/own_clips
```

The published checkpoint was trained on MMI (acted adult expressions), so these
predictions are a pipeline demonstration on out-of-domain clips, not a
benchmark. Integrity checksums: [`SHA256SUMS`](SHA256SUMS).
