"""Build a labels-with-fold CSV from the official DFEW split archives.

The official DFEW distribution ships ``EmoLabel_DataSplit/train(single-labeled)/set_k.csv``
and ``test(single-labeled)/set_k.csv`` with columns ``video_name,label`` (1-7).
This script joins the five test folds into one table with columns
``file,label,fold`` that ``train.py --fold-col fold`` can consume directly.

Usage:
    python scripts/prepare_dfew_folds.py \
        --splits data/dfew_splits \
        --out runs/dfew_labels_folds.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

LABELS = {
    1: "Happiness",
    2: "Sadness",
    3: "Neutral",
    4: "Anger",
    5: "Surprise",
    6: "Disgust",
    7: "Fear",
}
N_CLIPS = 11697


def main() -> int:
    parser = argparse.ArgumentParser(description="Join DFEW official folds into one CSV.")
    parser.add_argument("--splits", required=True, help="directory with train/test set_k.csv")
    parser.add_argument("--out", required=True, help="output CSV (file,label,fold)")
    args = parser.parse_args()

    root = Path(args.splits)
    rows = []
    for fold in range(1, 6):
        train = pd.read_csv(root / f"train(single-labeled)/set_{fold}.csv")
        test = pd.read_csv(root / f"test(single-labeled)/set_{fold}.csv")
        overlap = set(train.video_name) & set(test.video_name)
        if overlap:
            raise ValueError(f"fold {fold}: {len(overlap)} clips in both train and test")
        if len(train) + len(test) != N_CLIPS:
            raise ValueError(f"fold {fold}: expected {N_CLIPS} clips, got {len(train) + len(test)}")
        for _, row in test.iterrows():
            rows.append(
                {
                    "file": str(row.video_name),
                    "label": LABELS[int(row.label)],
                    "fold": fold,
                }
            )

    frame = pd.DataFrame(rows)
    if not frame.file.is_unique:
        raise ValueError("a clip appears in more than one test fold")
    frame.to_csv(args.out, index=False)
    print(f"{len(frame)} clips written to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
