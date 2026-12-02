# Data contract

## What is not published

This repository contains **no data and no model weights**. In particular, it
does not ship the CK+ or MMI extracted CSVs, for three reasons:

1. **They are derivatives of the original recordings.** An AU/VA table is
   computed from the videos; the dataset licences (CK+, MMI) are academic-use
   licences that do not grant redistribution, and replacing videos with CSVs
   does not change that.
2. **They may still be personal data.** AU dynamics are a behavioural
   signature. Even without names or frames, publishing them creates
   re-identification risk that the original videos do not create less.
3. **The toolkit does not need them.** The synthetic generator in
   `examples/make_synthetic.py` exercises every code path; real numbers should
   be produced on data each user is entitled to hold.

If you want to share a real extraction, request written permission from the
corpus owners and host it separately (for example on Zenodo) under a data-use
agreement, with its own licence. Do not add it to this repository.

## Descriptor CSV format

One CSV per clip, one row per decoded frame. The expected columns are the ones
written by `extract.py` (Py-Feat `Detectorv2`):

```
index,AU01,AU02,AU04,AU05,AU06,AU07,AU09,AU10,AU11,AU12,AU14,AU15,AU17,
AU20,AU23,AU24,AU25,AU26,AU28,AU43,gaze_pitch,gaze_yaw,gaze_angle,valence,arousal
```

* At least one column starting with `AU` is required; the 20 standard AUs are
  recommended.
* `valence` / `arousal` are optional (`--no-va` disables them).
* `gaze_*`, `index`, `frame` and `timestamp` are ignored by the feature stage.
* Separators `,`, `;` and tab are accepted; the `index` column is dropped.

AU columns must be non-negative; valence and arousal are signed.

## Label file

```csv
file,label,subject
S001-001.csv,happiness,S001
S001-002.csv,sadness,S001
```

* Matching ignores case, extension and separators: `S005-001`, `S005_001.csv`
  and `S005 001` all refer to the same clip. The aliases
  `csv_filename` and `emotion_name` are also accepted, so existing metadata
  files work unchanged.
* `subject` is optional; when present, `train.py --group-col` uses it for a
  grouped split.
* Without a label file, the parent directory name is used as the label, so this
  layout also works:

```
data/
  happiness/clip_001.csv
  sadness/clip_002.csv
```

## Frame rate and window length

`--fps` and `--interp` control the interpolation timestamps. Timestamps are
min–max normalised per sequence, so the absolute frame rate does not change the
features; what matters is the **duration** of the 16-frame window. At 30 fps and
`--interp 1`, a window spans ~0.53 s; at `--interp 4` it corresponds to ~0.13 s
of original video. Document the setting you use when comparing runs.

## Example clips

`examples/own_clips/` contains six short descriptor tables recorded by the
repository author, published with consent under CC BY-NC 4.0. They contain no
images, videos or identifiers. They exist only so that `demo_predic.py` can be
tried without a dataset; they are not a benchmark and not part of any corpus.

## Extraction

```bash
python extract.py /path/to/videos -o data/my_extractions \
    --skip-frames 1 --min-face-ratio 0.05
```

`--min-face-ratio 0.05` keeps only faces covering at least 5 % of the frame area,
which removes small background faces in portraits and group shots. Use
`--verbose` to log the observed ratios and recalibrate for your footage.
