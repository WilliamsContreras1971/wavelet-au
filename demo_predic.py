"""Compact, human-readable predictions from a trained Wavelet-AU checkpoint.

Unlike ``predict.py`` (which writes a full CSV), this script prints one summary
block per descriptor file, for quick demos:

    S001-100_pyfeat-1.csv | 36 secuencias | Surprise (0,615)
      Anger 0,048 · Disgust 0,045 · Fear 0,219 · Happiness 0,031 · Sadness 0,042

Usage
-----
    python demo_predic.py --model runs/mmi_gru_temporal/model.pth \
        --data examples/S001-100_pyfeat-1.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np
import torch

from core import (
    build_model,
    csv_to_sequences,
    discover_csv_files,
    load_checkpoint,
    metadata_to_configs,
    predict_probabilities,
)


def fmt(value: float, decimals: int = 3, decimal: str = "comma") -> str:
    """Format a probability, with a comma or a point as decimal separator."""
    text = f"{value:.{decimals}f}"
    return text.replace(".", ",") if decimal == "comma" else text


def format_summary(
    name: str,
    n_sequences: int,
    classes: Sequence[str],
    probabilities: np.ndarray,
    decimal: str = "comma",
) -> str:
    """Build the two-line summary block for one file."""
    probabilities = np.asarray(probabilities, dtype=float)
    top = int(np.argmax(probabilities))
    head = (
        f"{name} | {n_sequences} secuencias | {classes[top]} "
        f"({fmt(probabilities[top], 3, decimal)})"
    )
    # The predicted class is already in the headline; list the rest so the
    # block stays compact and does not repeat the top probability.
    detail = "  " + " · ".join(
        f"{name} {fmt(float(probability), 3, decimal)}"
        for index, (name, probability) in enumerate(zip(classes, probabilities))
        if index != top
    )
    return f"{head}\n{detail}"


def resolve_device(requested: Optional[str], backbone: str) -> torch.device:
    device = torch.device(requested or ("cuda" if torch.cuda.is_available() else "cpu"))
    if backbone == "bimamba" and device.type != "cuda":
        raise RuntimeError("this checkpoint uses BiMamba, which requires a CUDA device")
    return device


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Print compact per-file predictions from a Wavelet-AU checkpoint."
    )
    parser.add_argument("--model", required=True, help="checkpoint written by train.py")
    parser.add_argument("--data", required=True, help="CSV file or directory of CSVs")
    parser.add_argument("--out", default=None, help="optional CSV with the full table")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--decimal",
        choices=("comma", "point"),
        default="comma",
        help="decimal separator in the printed summary (default: comma)",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    state_dict, metadata = load_checkpoint(args.model)
    preprocess, model_config = metadata_to_configs(metadata)
    classes: List[str] = list(metadata["classes"])
    device = resolve_device(args.device, model_config.backbone)

    model = build_model(int(metadata["input_dim"]), len(classes), model_config)
    model.load_state_dict(state_dict)
    model.eval()
    model.to(device)

    data_path = Path(args.data)
    files = [data_path] if data_path.is_file() else discover_csv_files(data_path)
    if not files:
        raise FileNotFoundError(f"no CSV files found under {data_path}")

    rows = []
    for path in files:
        sequences = csv_to_sequences(path, preprocess)
        if len(sequences) == 0:
            print(f"{path.name} | demasiado corto, omitido")
            continue
        probabilities = predict_probabilities(model, sequences, device, args.batch_size)
        mean = probabilities.mean(axis=0)
        print(format_summary(path.name, len(sequences), classes, mean, args.decimal))
        rows.append({"file": path.name, "n_sequences": len(sequences),
                     "prediction": classes[int(np.argmax(mean))],
                     **{f"p_{name}": float(value) for name, value in zip(classes, mean)}})

    if args.out and rows:
        import pandas as pd

        output = Path(args.out)
        output.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(output, index=False)
        print(f"\nTabla completa: {output}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
