"""Synthetic descriptor generator for trying the toolkit without any dataset.

Creates a directory of Py-Feat-shaped CSVs and a ``labels.csv`` with three
emotion classes. The AU patterns are deliberately simple and separable so that
a short training run converges; this is a smoke-test fixture, not a benchmark.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

AUS = [
    "AU01",
    "AU02",
    "AU04",
    "AU05",
    "AU06",
    "AU07",
    "AU09",
    "AU10",
    "AU11",
    "AU12",
    "AU14",
    "AU15",
    "AU17",
    "AU20",
    "AU23",
    "AU24",
    "AU25",
    "AU26",
    "AU28",
    "AU43",
]

PROFILES = {
    "happiness": {"AU06": 0.8, "AU12": 0.9, "AU25": 0.4},
    "sadness": {"AU01": 0.5, "AU04": 0.8, "AU15": 0.7},
    "surprise": {"AU01": 0.9, "AU02": 0.8, "AU05": 0.9, "AU26": 0.6},
}


def make_clip(rng: np.random.Generator, label: str, n_frames: int) -> pd.DataFrame:
    baseline = rng.uniform(0.0, 0.08, size=(n_frames, len(AUS)))
    frame = pd.DataFrame(baseline, columns=AUS)

    profile = PROFILES[label]
    for au, amplitude in profile.items():
        onset = rng.integers(5, max(6, n_frames // 3))
        peak = onset + rng.integers(5, 10)
        curve = np.zeros(n_frames)
        ramp = np.linspace(0.0, 1.0, peak - onset)
        curve[onset:peak] = ramp
        decay = np.linspace(1.0, 0.4, max(1, n_frames - peak))
        curve[peak:] = decay[: n_frames - peak]
        frame[au] = np.clip(frame[au] + amplitude * curve, 0.0, 1.0)

    frame["gaze_pitch"] = rng.normal(0.0, 0.05, n_frames)
    frame["gaze_yaw"] = rng.normal(0.0, 0.05, n_frames)
    frame["gaze_angle"] = rng.uniform(0.0, 0.1, n_frames)

    valence = {"happiness": 0.6, "sadness": -0.6, "surprise": 0.1}[label]
    arousal = {"happiness": 0.4, "sadness": -0.2, "surprise": 0.7}[label]
    frame["valence"] = np.clip(valence + rng.normal(0.0, 0.05, n_frames), -1.0, 1.0)
    frame["arousal"] = np.clip(arousal + rng.normal(0.0, 0.05, n_frames), -1.0, 1.0)
    frame.insert(0, "index", np.arange(n_frames))
    return frame


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate synthetic AU+VA descriptor CSVs.")
    parser.add_argument("--out", default="data/synthetic")
    parser.add_argument("--clips-per-class", type=int, default=15)
    parser.add_argument("--frames", type=int, default=80)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    output = Path(args.out)
    output.mkdir(parents=True, exist_ok=True)

    rows = []
    for label in PROFILES:
        for index in range(args.clips_per_class):
            name = f"{label}_{index:03d}.csv"
            frame = make_clip(rng, label, args.frames)
            frame.to_csv(output / name, index=False)
            rows.append({"file": name, "label": label, "subject": f"{label}_{index:03d}"})

    pd.DataFrame(rows).to_csv(output / "labels.csv", index=False)
    print(f"{len(rows)} clips written to {output}")
    print(f"labels: {output / 'labels.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
