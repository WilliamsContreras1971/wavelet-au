"""Run inference with a trained Wavelet-AU checkpoint.

Example
-------
    python predict.py --model runs/demo/model.pth --data data/synthetic \
        --out runs/demo/predictions.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch

from core import (
    build_model,
    canonical_key,
    compute_metrics,
    csv_to_sequences,
    discover_csv_files,
    load_checkpoint,
    load_label_file,
    metadata_to_configs,
    predict_probabilities,
)


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict clip labels with a Wavelet-AU model.")
    parser.add_argument("--model", required=True, help="checkpoint written by train.py")
    parser.add_argument("--data", required=True, help="CSV file or directory of CSVs")
    parser.add_argument("--out", required=True, help="output CSV path")
    parser.add_argument("--labels", default=None, help="optional file,label CSV to score predictions")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default=None)
    return parser.parse_args(argv)


def resolve_device(requested: Optional[str], backbone: str) -> torch.device:
    device = torch.device(requested or ("cuda" if torch.cuda.is_available() else "cpu"))
    if backbone == "bimamba" and device.type != "cuda":
        raise RuntimeError("this checkpoint uses BiMamba, which requires a CUDA device")
    return device


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    state_dict, metadata = load_checkpoint(args.model)
    preprocess, model_config = metadata_to_configs(metadata)
    classes: List[str] = list(metadata["classes"])
    input_dim = int(metadata["input_dim"])
    device = resolve_device(args.device, model_config.backbone)

    model = build_model(input_dim, len(classes), model_config)
    model.load_state_dict(state_dict)
    model.eval()
    model.to(device)

    data_path = Path(args.data)
    files = [data_path] if data_path.is_file() else discover_csv_files(data_path)
    if not files:
        raise FileNotFoundError(f"no CSV files found under {data_path}")

    labels_lookup: Dict[str, str] = {}
    if args.labels:
        labels_lookup, _ = load_label_file(args.labels)

    rows: List[Dict[str, object]] = []
    y_true: List[str] = []
    y_pred: List[str] = []

    for path in files:
        try:
            sequences = csv_to_sequences(path, preprocess)
        except ValueError as error:
            print(f"warning: skipped {path.name}: {error}")
            continue
        if len(sequences) == 0:
            print(f"warning: {path.name} is too short, skipped")
            continue
        probabilities = predict_probabilities(model, sequences, device, args.batch_size)
        mean = probabilities.mean(axis=0)
        prediction = classes[np.argmax(mean)]

        row: Dict[str, object] = {
            "file": path.name,
            "n_sequences": int(len(sequences)),
            "prediction": prediction,
        }
        for index, name in enumerate(classes):
            row[f"p_{name}"] = float(mean[index])
        rows.append(row)

        if labels_lookup:
            truth = labels_lookup.get(canonical_key(path.name))
            if truth is not None:
                y_true.append(truth)
                y_pred.append(prediction)

    if not rows:
        raise ValueError("no predictions were produced")

    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output, index=False)
    print(f"predictions: {output} ({len(rows)} files)")

    if labels_lookup and y_true:
        mapping = {name: index for index, name in enumerate(classes)}
        unknown = [label for label in y_true if label not in mapping]
        if unknown:
            print(f"warning: {len(unknown)} files have labels outside the checkpoint classes")
        true_indices = [mapping[label] for label in y_true if label in mapping]
        pred_indices = [
            mapping[prediction] for label, prediction in zip(y_true, y_pred) if label in mapping
        ]
        metrics = compute_metrics(true_indices, pred_indices)
        print(
            f"accuracy {metrics['accuracy']:.4f} | uar {metrics['uar']:.4f} | "
            f"f1 {metrics['f1_weighted']:.4f} | n={metrics['n']}"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
