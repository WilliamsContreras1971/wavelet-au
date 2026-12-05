"""Train a Wavelet-AU classifier with k-fold cross-validation.

Examples
--------
    python train.py --data data/synthetic --labels data/synthetic/labels.csv \
        --backbone gru --out runs/demo

    python train.py --data data/CK_PyFeat --labels data/ck_labels.csv \
        --backbone bimamba --group-col subject --folds 5 --out runs/ck
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import DataLoader

from core import (
    ModelConfig,
    PreprocessConfig,
    SequenceDataset,
    build_dataset,
    build_metadata,
    build_model,
    canonical_key,
    classification_report_text,
    dump_json,
    fit,
    save_checkpoint,
    set_seed,
    train_one_epoch,
)


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a Wavelet-AU sequence classifier.")
    parser.add_argument("--data", required=True, help="directory containing one CSV per clip")
    parser.add_argument("--labels", default=None, help="CSV with file,label[,subject]")
    parser.add_argument("--out", required=True, help="output directory")
    parser.add_argument("--group-col", action="store_true", help="use the 'subject' column for grouped CV")
    parser.add_argument(
        "--fold-col",
        default=None,
        help="use a fixed column of the labels CSV (e.g. 'fold') as the fold assignment",
    )
    parser.add_argument("--cache", default=None, help="directory for a float32 sequence cache")
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="build or load the cache and exit without training",
    )
    parser.add_argument("--backbone", choices=("gru", "gru_attn", "gru_mhap", "bimamba", "lstm_attn"), default="gru")
    parser.add_argument("--window", type=int, default=16)
    parser.add_argument("--seq-len", type=int, default=32)
    parser.add_argument("--stride", type=int, default=8)
    parser.add_argument("--level", type=int, default=4)
    parser.add_argument("--wavelet", default="db1")
    parser.add_argument("--mode", choices=("periodization", "symmetric"), default="periodization")
    parser.add_argument("--axis", choices=("temporal", "none", "channels"), default="temporal")
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--interp", type=int, default=4)
    parser.add_argument("--no-va", action="store_true", help="use action units only")
    parser.add_argument("--zeros-as-missing", action="store_true")
    parser.add_argument(
        "--bands",
        default=None,
        help="comma-separated wavelet bands to keep, e.g. cA4,cD3,cD1 (default: all)",
    )
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--final-epochs", type=int, default=0, help="0 = mean best epochs across folds")
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument(
        "--fixed-epochs",
        action="store_true",
        help="disable early stopping and report the last epoch of each fold",
    )
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--monitor", choices=("uar", "f1", "accuracy", "loss"), default="uar")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-augment", action="store_true")
    parser.add_argument("--device", default=None)
    parser.add_argument("--d-model", type=int, default=96)
    parser.add_argument("--n-layers", type=int, default=4)
    parser.add_argument("--lstm-units", type=int, default=128)
    parser.add_argument("--gru-hidden", type=int, default=48)
    parser.add_argument("--gru-layers", type=int, default=2)
    parser.add_argument("--attention-heads", type=int, default=4)
    return parser.parse_args(argv)


def make_preprocess(args: argparse.Namespace) -> PreprocessConfig:
    config = PreprocessConfig(
        window=args.window,
        seq_len=args.seq_len,
        stride=args.stride,
        wavelet=args.wavelet,
        level=args.level,
        mode=args.mode,
        axis=args.axis,
        fps=args.fps,
        interp=args.interp,
        include_va=not args.no_va,
        zeros_as_missing=args.zeros_as_missing,
        bands=(
            tuple(part.strip() for part in args.bands.split(",") if part.strip())
            if args.bands
            else None
        ),
    )
    config.validate()
    return config


def make_model_config(args: argparse.Namespace, backbone: str) -> ModelConfig:
    config = ModelConfig(
        backbone=backbone,
        d_model=args.d_model,
        n_layers=args.n_layers,
        gru_hidden=args.gru_hidden,
        gru_layers=args.gru_layers,
        attention_heads=args.attention_heads,
        lstm_units=args.lstm_units,
    )
    config.validate()
    return config


def resolve_device(requested: Optional[str], backbone: str) -> torch.device:
    device = torch.device(requested or ("cuda" if torch.cuda.is_available() else "cpu"))
    if backbone == "bimamba":
        if device.type != "cuda":
            raise RuntimeError(
                "the BiMamba backbone needs a CUDA device (the Mamba kernels have no CPU "
                "fallback). Use --backbone gru or run on a GPU."
            )
    return device


def build_loader(
    sequences: np.ndarray,
    labels: np.ndarray,
    batch_size: int,
    augment: bool,
    shuffle: bool,
    seed: int,
    indices: Optional[np.ndarray] = None,
) -> DataLoader:
    dataset = SequenceDataset(sequences, labels, augment=augment, seed=seed, indices=indices)
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator if shuffle else None,
        drop_last=False,
    )


def load_or_build(args: argparse.Namespace, preprocess: PreprocessConfig):
    """Build the sequence tensor once and cache it as float32."""
    cache = Path(args.cache) if args.cache else None
    if cache is not None:
        # A single cache directory is shared by every axis/interp/window; give
        # each configuration its own subdirectory so switching arms never
        # overwrites or rebuilds another configuration's features.
        bands_tag = "b-" + "-".join(preprocess.bands) if preprocess.bands else "b-all"
        cache = cache / (
            f"axis-{preprocess.axis}_i{preprocess.interp}_w{preprocess.window}"
            f"_l{preprocess.level}_s{preprocess.seq_len}_{preprocess.stride}_{bands_tag}"
        )
    meta_path = cache / "meta.json" if cache else None
    expected = {
        "preprocess": asdict(preprocess),
        "labels": str(Path(args.labels).resolve()) if args.labels else None,
        "data": str(Path(args.data).resolve()),
    }
    if cache and meta_path.exists():
        meta = json.loads(meta_path.read_text())
        if meta == expected and (cache / "X.npy").exists():
            print(f"loading cache from {cache}")
            sequences = np.load(cache / "X.npy")
            labels = np.load(cache / "labels.npy", allow_pickle=True).tolist()
            subjects = np.load(cache / "subjects.npy", allow_pickle=True).tolist()
            files = np.load(cache / "files.npy", allow_pickle=True).tolist()
            return sequences, labels, subjects, files

    sequences, labels, subjects, files = build_dataset(
        args.data, preprocess, labels_csv=args.labels
    )
    sequences = np.asarray(sequences, dtype=np.float32)

    if cache:
        cache.mkdir(parents=True, exist_ok=True)
        np.save(cache / "X.npy", sequences)
        np.save(cache / "labels.npy", np.asarray(labels, dtype=object))
        np.save(cache / "subjects.npy", np.asarray(subjects, dtype=object))
        np.save(cache / "files.npy", np.asarray(files, dtype=object))
        meta_path.write_text(json.dumps(expected))
        print(f"cache written to {cache}")
    return sequences, labels, subjects, files


def load_fold_map(labels_csv: str, fold_col: str):
    import pandas as pd

    frame = pd.read_csv(labels_csv)
    lower = {str(column).lower(): column for column in frame.columns}
    file_column = lower.get("file") or lower.get("csv_filename") or lower.get("filename")
    fold_column = lower.get(fold_col.lower())
    if file_column is None or fold_column is None:
        raise ValueError(f"{labels_csv} needs a file column and a '{fold_col}' column")
    return {
        canonical_key(row[file_column]): int(row[fold_column])
        for _, row in frame.iterrows()
    }


def cross_validate(
    sequences: np.ndarray,
    labels: np.ndarray,
    classes: List[str],
    indices,
    args: argparse.Namespace,
    model_config: ModelConfig,
    device: torch.device,
) -> Dict[str, object]:
    fold_metrics: List[Dict[str, float]] = []
    best_epochs: List[int] = []
    best_fold_index = -1
    best_fold_score = float("-inf")
    report_predictions: Optional[np.ndarray] = None
    report_targets: Optional[np.ndarray] = None
    n_folds = len(indices)

    for fold, (train_index, val_index) in enumerate(indices):
        train_loader = build_loader(
            sequences,
            labels,
            args.batch_size,
            augment=not args.no_augment,
            shuffle=True,
            seed=args.seed + fold,
            indices=train_index,
        )
        val_loader = build_loader(
            sequences,
            labels,
            args.batch_size,
            augment=False,
            shuffle=False,
            seed=args.seed + fold,
            indices=val_index,
        )
        model = build_model(sequences.shape[2], len(classes), model_config).to(device)
        result = fit(
            model,
            train_loader,
            val_loader,
            device,
            epochs=args.epochs,
            patience=args.patience,
            lr=args.lr,
            weight_decay=args.weight_decay,
            monitor=args.monitor,
            fixed_epochs=args.fixed_epochs,
        )
        if result.best_metrics is None:
            raise RuntimeError(f"fold {fold + 1} produced no metrics")
        fold_metrics.append(result.best_metrics)
        best_epochs.append(result.best_epoch)
        if result.best_metrics["uar"] > best_fold_score:
            best_fold_score = result.best_metrics["uar"]
            best_fold_index = fold
            report_predictions = result.best_predictions
            report_targets = result.best_targets
        print(
            f"[fold {fold + 1}/{n_folds}] epoch {result.best_epoch:02d} | "
            f"acc {result.best_metrics['accuracy']:.4f} | "
            f"uar {result.best_metrics['uar']:.4f} | "
            f"f1 {result.best_metrics['f1_weighted']:.4f}"
        )

    names = ("accuracy", "uar", "f1_weighted")
    summary = {
        name: {
            "mean": float(np.mean([row[name] for row in fold_metrics])),
            "std": float(np.std([row[name] for row in fold_metrics])),
        }
        for name in names
    }
    return {
        "fold_metrics": fold_metrics,
        "best_epochs": best_epochs,
        "mean_best_epoch": round(float(np.mean(best_epochs))),
        "best_fold": best_fold_index + 1,
        "summary": summary,
        "report_predictions": report_predictions,
        "report_targets": report_targets,
    }


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    set_seed(args.seed)
    preprocess = make_preprocess(args)
    model_config = make_model_config(args, args.backbone)
    device = resolve_device(args.device, args.backbone)

    sequences, label_names, subjects, files = load_or_build(args, preprocess)
    if args.prepare_only:
        print(f"prepared {len(sequences)} sequences with input_dim={sequences.shape[2]}")
        return 0
    encoder = LabelEncoder()
    labels = encoder.fit_transform(label_names)
    classes = [str(c) for c in encoder.classes_]
    input_dim = int(sequences.shape[2])

    print(f"data: {len(np.unique(files))} files | {len(sequences)} sequences | input_dim={input_dim}")
    print(f"classes: {classes}")
    print(f"device: {device} | backbone: {args.backbone} | axis: {preprocess.axis}")

    if args.fold_col:
        fold_map = load_fold_map(args.labels, args.fold_col)
        folds = np.asarray([fold_map[canonical_key(name)] for name in files])
        indices = [
            (np.where(folds != fold)[0], np.where(folds == fold)[0])
            for fold in sorted(np.unique(folds))
        ]
        print(f"using fixed folds from column '{args.fold_col}': {sorted(np.unique(folds))}")
    elif args.group_col and not subjects:
        print("warning: --group-col requested but the label file has no 'subject' column")
        splitter = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
        indices = list(splitter.split(np.zeros(len(labels)), labels))
    elif args.group_col and subjects:
        splitter = StratifiedGroupKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
        indices = list(splitter.split(np.zeros(len(labels)), labels, np.asarray(subjects)))
    else:
        splitter = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
        indices = list(splitter.split(np.zeros(len(labels)), labels))

    output_dir = Path(args.out)
    output_dir.mkdir(parents=True, exist_ok=True)

    cv = cross_validate(sequences, labels, classes, indices, args, model_config, device)
    summary = cv["summary"]
    print(
        f"\nCV ({len(indices)}-fold): "
        f"acc {summary['accuracy']['mean']:.4f} ± {summary['accuracy']['std']:.4f} | "
        f"uar {summary['uar']['mean']:.4f} ± {summary['uar']['std']:.4f} | "
        f"f1 {summary['f1_weighted']['mean']:.4f} ± {summary['f1_weighted']['std']:.4f}"
    )

    final_epochs = args.final_epochs or int(cv["mean_best_epoch"])
    print(f"\nTraining final model on 100 % of the data for {final_epochs} epoch(s)")
    full_loader = build_loader(
        sequences,
        labels,
        args.batch_size,
        augment=not args.no_augment,
        shuffle=True,
        seed=args.seed + 10_000,
    )
    final_model = build_model(input_dim, len(classes), model_config).to(device)
    optimizer = torch.optim.AdamW(final_model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=final_epochs)
    criterion = nn.CrossEntropyLoss()
    for epoch in range(1, final_epochs + 1):
        loss, accuracy = train_one_epoch(final_model, full_loader, optimizer, criterion, device)
        scheduler.step()
        print(f"[final {epoch}/{final_epochs}] loss {loss:.4f} | acc {accuracy:.4f}")

    cv_summary = {
        key: value
        for key, value in cv.items()
        if key not in ("report_predictions", "report_targets")
    }
    metadata = build_metadata(
        classes,
        input_dim,
        preprocess,
        model_config,
        extra={
            "cv": cv_summary,
            "seed": args.seed,
            "folds": args.folds,
            "grouped": bool(args.group_col and subjects),
            "environment": {
                "python": sys.version.split()[0],
                "platform": platform.platform(),
                "torch": str(torch.__version__),
                "cuda": torch.version.cuda if torch.cuda.is_available() else None,
            },
        },
    )
    checkpoint = save_checkpoint(output_dir / "model.pth", final_model, metadata)
    dump_json(output_dir / "metrics.json", metadata)

    if cv["report_predictions"] is not None and cv["report_targets"] is not None:
        report = classification_report_text(
            cv["report_targets"], cv["report_predictions"], classes
        )
    else:
        report = ""
    (output_dir / "report.txt").write_text(report, encoding="utf-8")

    print(f"\ncheckpoint: {checkpoint}")
    print(f"metrics:    {output_dir / 'metrics.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
