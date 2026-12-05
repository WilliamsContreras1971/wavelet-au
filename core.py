"""Core of the Wavelet-AU toolkit: features, data, models, metrics.

The scientific contract lives in :func:`wavelet_transform`: a four-level Haar
DWT is applied to **each descriptor channel along time**, over a window of 16
frames. Every channel yields ``2 ** level`` coefficients, so 20 AUs plus
valence/arousal produce ``22 * 16 = 352`` coefficients; a normalised timestamp
makes 353 features per sequence step.

Everything else (models, cross-validation, checkpointing) is deliberately
generic: no dataset names, no subject-id patterns, no hard-coded paths.
"""

from __future__ import annotations

import copy
import json
import random
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import pywt
import torch
import torch.nn as nn
from scipy.interpolate import Akima1DInterpolator
from sklearn.metrics import accuracy_score, classification_report, f1_score, recall_score
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

__version__ = "0.5.2"

CONTROL_COLUMNS = ("frame", "timestamp", "index")
SIGNED_COLUMNS = ("valence", "arousal")
WAVELET_AXES = ("temporal", "none", "channels")


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class PreprocessConfig:
    """Temporal resampling and wavelet packing.

    ``axis`` controls the transform:

    * ``temporal`` (default): DWT along the 16 frames of each channel.
    * ``none``: raw flattened window, the ablation baseline.
    * ``channels``: legacy transform across the descriptor vector of each frame
      (385 features); kept for comparison with older code only.
    """

    window: int = 16
    seq_len: int = 32
    stride: int = 8
    wavelet: str = "db1"
    level: int = 4
    mode: str = "periodization"
    axis: str = "temporal"
    fps: float = 30.0
    interp: int = 4
    include_va: bool = True
    zeros_as_missing: bool = False
    #: Wavelet bands to keep, in ``wavedec`` order. ``None`` keeps all bands.
    bands: Optional[Tuple[str, ...]] = None

    def validate(self) -> None:
        if self.axis not in WAVELET_AXES:
            raise ValueError(f"axis must be one of {WAVELET_AXES}, got {self.axis!r}")
        if self.window < 1 or self.seq_len < 1 or self.stride < 1 or self.interp < 1:
            raise ValueError("window, seq_len, stride and interp must be >= 1")
        if self.level < 0:
            raise ValueError("level must be >= 0")
        if self.axis == "temporal" and self.window % (2 ** self.level) != 0:
            raise ValueError(
                f"temporal DWT with level={self.level} needs a window divisible by "
                f"{2 ** self.level}; got {self.window}"
            )
        if self.bands:
            if self.axis != "temporal":
                raise ValueError("band selection is only supported with axis='temporal'")
            valid = set(band_names(self.level))
            unknown = set(self.bands) - valid
            if unknown:
                raise ValueError(
                    f"unknown bands {sorted(unknown)}; valid bands for level "
                    f"{self.level}: {sorted(valid)}"
                )


@dataclass(frozen=True)
class ModelConfig:
    """Classifier architecture."""

    backbone: str = "gru"  # "gru" | "gru_attn" | "gru_mhap" | "bimamba" | "lstm_attn"
    d_model: int = 96
    n_layers: int = 4
    d_state: int = 16
    d_conv: int = 4
    expand: int = 2
    gru_hidden: int = 48
    gru_layers: int = 2
    lstm_units: int = 128
    attention_heads: int = 4
    attention_ffn: int = 64
    dropout: float = 0.3
    head_dims: Tuple[int, int, int] = (128, 64, 32)

    def validate(self) -> None:
        if self.backbone not in ("gru", "gru_attn", "gru_mhap", "bimamba", "lstm_attn"):
            raise ValueError(
                "backbone must be 'gru', 'gru_attn', 'gru_mhap', 'bimamba' or 'lstm_attn'"
            )


# ---------------------------------------------------------------------------
# Wavelet features
# ---------------------------------------------------------------------------
def band_names(level: int) -> List[str]:
    """Band names returned by ``pywt.wavedec`` for ``level``."""
    return [f"cA{level}"] + [f"cD{j}" for j in range(level, 0, -1)]


def band_indices(level: int, bands: Sequence[str]) -> List[int]:
    """Map band names to positions in the ``wavedec`` coefficient list."""
    names = band_names(level)
    return [names.index(name) for name in bands]


def coefficients_per_channel(config: PreprocessConfig) -> int:
    """Expected number of wavelet coefficients per channel (``2 ** level``)."""
    if config.axis != "temporal":
        raise ValueError("coefficients_per_channel only applies to axis='temporal'")
    return 2 ** config.level


def wavelet_transform(window: np.ndarray, config: PreprocessConfig) -> np.ndarray:
    """Transform one ``(window, channels)`` block into a flat feature vector.

    ``axis='temporal'`` applies ``pywt.wavedec`` to each channel's 16-sample
    trajectory and concatenates channel by channel (channel-major order).
    """
    # pywt requires a writable buffer; pandas 3 returns read-only views.
    window = np.array(window, dtype=float, copy=True)
    if window.ndim != 2:
        raise ValueError(f"window must be 2-D (frames x channels), got {window.shape}")

    if config.axis == "none":
        return window.reshape(-1)

    if config.axis == "temporal":
        packed = []
        selected = (
            band_indices(config.level, config.bands) if config.bands else None
        )
        for channel in range(window.shape[1]):
            coefficients = pywt.wavedec(
                window[:, channel], config.wavelet, level=config.level, mode=config.mode
            )
            if selected is not None:
                coefficients = [coefficients[index] for index in selected]
            packed.append(np.concatenate(coefficients))
        return np.concatenate(packed)

    # Legacy: transform across the descriptor vector of each frame.
    packed = []
    for frame in window:
        coefficients = pywt.wavedec(frame, config.wavelet, level=config.level, mode=config.mode)
        packed.append(np.concatenate(coefficients))
    return np.concatenate(packed)


def packed_dim(n_channels: int, config: PreprocessConfig) -> int:
    """Number of features produced by one window, before the timestamp."""
    if config.axis == "temporal":
        coefficients = pywt.wavedec(
            np.zeros(config.window, dtype=float),
            config.wavelet,
            level=config.level,
            mode=config.mode,
        )
        if config.bands:
            coefficients = [coefficients[i] for i in band_indices(config.level, config.bands)]
        return n_channels * int(sum(len(block) for block in coefficients))
    if config.axis == "none":
        return n_channels * config.window
    probe = np.zeros(n_channels, dtype=float)
    per_frame = int(sum(len(c) for c in pywt.wavedec(probe, config.wavelet, level=config.level)))
    return per_frame * config.window


def extract_features(window: np.ndarray, config: PreprocessConfig) -> np.ndarray:
    """Wavelet features with non-finite values replaced by zero."""
    return np.nan_to_num(wavelet_transform(window, config), nan=0.0, posinf=0.0, neginf=0.0)


def reconstruct_channel(
    coefficients: Sequence[np.ndarray],
    wavelet: str = "db1",
    mode: str = "periodization",
) -> np.ndarray:
    """Inverse DWT for one channel (used by the reconstruction test)."""
    return pywt.waverec(list(coefficients), wavelet, mode=mode)


# ---------------------------------------------------------------------------
# Tabular I/O and interpolation
# ---------------------------------------------------------------------------
def read_table(path: str | Path) -> pd.DataFrame:
    """Read a descriptor CSV (comma, semicolon or tab separated)."""
    frame = pd.read_csv(path, sep="[;\t,]", engine="python")
    drop = [
        column
        for column in frame.columns
        if str(column).lower() == "index" or "Unnamed" in str(column)
    ]
    return frame.drop(columns=drop, errors="ignore")


def feature_columns(frame: pd.DataFrame, include_va: bool) -> List[str]:
    """Return AU (and optionally VA) columns in their original order."""
    columns = {str(column).upper(): column for column in frame.columns}
    aus = [original for upper, original in columns.items() if upper.startswith("AU")]
    if not aus:
        raise ValueError("no AU columns found: expected names such as AU01, AU06, AU12")
    selected = list(aus)
    if include_va:
        for name in ("VALENCE", "AROUSAL"):
            if name in columns:
                selected.append(columns[name])
    return selected


def interpolate_akima(frame: pd.DataFrame, config: PreprocessConfig) -> pd.DataFrame:
    """Upsample descriptor columns with Akima interpolation.

    Zeros are only treated as missing when ``zeros_as_missing`` is set, because
    in Py-Feat output a zero AU intensity usually means "not active", not
    "detection failed". Action-unit values are clipped to non-negative after
    interpolation; valence and arousal may stay negative.
    """
    frame = frame.copy()
    if "frame" not in frame.columns:
        frame["frame"] = np.arange(1, len(frame) + 1)

    columns = [c for c in frame.columns if c.lower() not in CONTROL_COLUMNS]
    n_orig = len(frame)
    n_new = config.interp * (n_orig - 1) + 1 if n_orig else 0
    t_orig = np.arange(n_orig, dtype=float)
    t_new = np.linspace(0.0, n_orig - 1, n_new) if n_new else np.empty(0)

    data = np.zeros((n_new, len(columns)), dtype=float)
    for index, column in enumerate(columns):
        try:
            values = np.array(frame[column].to_numpy(dtype=float), copy=True)
        except (TypeError, ValueError):
            continue
        signed = column.lower() in SIGNED_COLUMNS
        if config.zeros_as_missing and not signed:
            values[values == 0] = np.nan

        valid = ~np.isnan(values)
        if valid.sum() < 2:
            data[:, index] = float(values[valid][0]) if valid.any() else 0.0
            continue
        try:
            interp = Akima1DInterpolator(t_orig[valid], values[valid])(t_new)
            if np.isnan(interp).any():
                interp = pd.Series(interp).ffill().bfill().to_numpy()
            data[:, index] = interp if signed else np.maximum(interp, 0.0)
        except Exception:
            data[:, index] = 0.0

    out = pd.DataFrame(data, columns=columns)
    out["frame"] = np.arange(1, len(out) + 1)
    out["timestamp"] = (out["frame"] - 1) / (config.fps * config.interp)
    return out


# ---------------------------------------------------------------------------
# Sequence construction
# ---------------------------------------------------------------------------
def build_sequences(
    matrix: np.ndarray,
    timestamps: np.ndarray,
    config: PreprocessConfig,
) -> np.ndarray:
    """Two-stage sliding window: wavelet window, then sequence of windows."""
    if len(matrix) < config.window:
        return np.empty((0, config.seq_len, packed_dim(matrix.shape[1], config) + 1))

    packed: List[np.ndarray] = []
    starts: List[float] = []
    for start in range(0, len(matrix) - config.window + 1):
        block = matrix[start : start + config.window]
        packed.append(extract_features(block, config))
        starts.append(float(timestamps[start]))

    windows = np.asarray(packed, dtype=float)
    window_times = np.asarray(starts, dtype=float)

    sequences: List[np.ndarray] = []
    for index in range(0, len(windows) - config.seq_len + 1, config.stride):
        block = windows[index : index + config.seq_len]
        times = window_times[index : index + config.seq_len]
        if len(times) > 1:
            span = float(times.max() - times.min())
            times = (times - times.min()) / (span + 1e-8)
        else:
            times = np.zeros_like(times)
        sequences.append(np.concatenate([times.reshape(-1, 1), block], axis=1))

    if not sequences:
        return np.empty((0, config.seq_len, windows.shape[1] + 1))
    return np.asarray(sequences, dtype=float)


def csv_to_sequences(path: str | Path, config: PreprocessConfig) -> np.ndarray:
    """Load one descriptor CSV and return its packed sequences."""
    frame = read_table(path)
    if frame.empty:
        return np.empty((0, config.seq_len, packed_dim(1, config) + 1))

    selected = feature_columns(frame, config.include_va)
    interpolated = interpolate_akima(frame[selected], config)
    matrix = interpolated[selected].to_numpy(dtype=float)
    timestamps = interpolated["timestamp"].to_numpy(dtype=float)
    return build_sequences(matrix, timestamps, config)


# ---------------------------------------------------------------------------
# Dataset assembly
# ---------------------------------------------------------------------------
def discover_csv_files(data_dir: str | Path) -> List[Path]:
    root = Path(data_dir)
    if not root.exists():
        raise FileNotFoundError(f"data directory not found: {root}")
    return sorted(
        path
        for path in root.rglob("*.csv")
        if path.is_file() and path.name.lower() != "labels.csv"
    )


def canonical_key(value: str | Path) -> str:
    """Normalise a clip identifier: ignore extension, case, separators.

    CK+ metadata uses ``S005-001`` while the extracted files are
    ``S005_001.csv``; both map to ``s005001``.
    """
    stem = Path(str(value)).stem.lower()
    return re.sub(r"[\W_]+", "", stem)


VARIANT_SUFFIX = re.compile(r"[_-]pyfeat(?:[_-](\d+))?$", re.IGNORECASE)


def base_clip_key(value: str | Path) -> str:
    """Canonical clip key, ignoring an extraction-variant suffix.

    MMI exports two mirror captures per clip (``_pyfeat-1`` and ``_pyfeat-2``);
    both map to the same clip key so the label file matches either of them.
    """
    stem = Path(str(value)).stem
    return canonical_key(VARIANT_SUFFIX.sub("", stem))


def select_variants(files: List[Path]) -> List[Path]:
    """Collapse duplicated mirror captures, preferring the ``-2`` variant."""
    grouped: Dict[str, Dict[str, Path]] = {}
    for path in files:
        match = VARIANT_SUFFIX.search(path.stem)
        variant = (match.group(1) if match and match.group(1) else "1")
        grouped.setdefault(base_clip_key(path), {})[variant] = path
    selected: List[Path] = []
    for key in sorted(grouped):
        variants = grouped[key]
        selected.append(variants.get("2") or variants.get("1") or next(iter(variants.values())))
    return selected


def load_label_file(path: str | Path) -> Tuple[Dict[str, str], Dict[str, str]]:
    """Read ``file,label[,subject]`` and return two lookup dictionaries.

    ``csv_filename`` / ``emotion_name`` are accepted as aliases, so metadata
    files written for older pipelines can be used without editing.
    """
    frame = pd.read_csv(path)
    lower = {str(column).lower(): column for column in frame.columns}
    file_column = lower.get("file") or lower.get("csv_filename") or lower.get("filename")
    label_column = lower.get("label") or lower.get("emotion_name") or lower.get("emotion")
    if file_column is None or label_column is None:
        raise ValueError(
            f"{path} must contain a file column (file/csv_filename) and a label "
            "column (label/emotion_name)"
        )
    subject_column = lower.get("subject")
    labels: Dict[str, str] = {}
    groups: Dict[str, str] = {}
    for _, row in frame.iterrows():
        key = canonical_key(row[file_column])
        labels[key] = str(row[label_column]).strip()
        if subject_column:
            groups[key] = str(row[subject_column]).strip()
    return labels, groups


def label_from_path(path: Path, data_dir: Path) -> str:
    """Fall back to the parent directory name as the label."""
    relative = path.relative_to(data_dir)
    if len(relative.parts) > 1:
        return relative.parts[0]
    return path.stem.split("_")[0]


def build_dataset(
    data_dir: str | Path,
    config: PreprocessConfig,
    labels_csv: Optional[str | Path] = None,
    label_column: bool = True,
) -> Tuple[np.ndarray, List[str], List[str], List[str]]:
    """Pack every CSV under ``data_dir`` into sequences.

    Returns ``(sequences, labels, subjects, files)``.  ``subjects`` is empty
    unless a label file with a ``subject`` column is provided.
    """
    root = Path(data_dir)
    files = select_variants(discover_csv_files(root))
    labels_lookup: Dict[str, str] = {}
    groups_lookup: Dict[str, str] = {}
    if labels_csv is not None:
        labels_lookup, groups_lookup = load_label_file(labels_csv)
        if not label_column:
            labels_lookup = {}

    sequences: List[np.ndarray] = []
    labels: List[str] = []
    subjects: List[str] = []
    used_files: List[str] = []

    for path in tqdm(files, desc="Packing descriptor files", unit="file"):
        if labels_lookup:
            label = labels_lookup.get(base_clip_key(path))
            if label is None:
                continue
        else:
            label = label_from_path(path, root)

        try:
            packed = csv_to_sequences(path, config)
        except ValueError as error:
            print(f"warning: skipped {path.name}: {error}")
            continue
        if len(packed) == 0:
            continue
        # Keep the accumulator in float32: a 4x-upsampled corpus would otherwise
        # hold two float64 copies (per-clip list + concatenation) and can trigger
        # the system OOM killer.
        sequences.append(packed.astype(np.float32, copy=False))
        labels.extend([label] * len(packed))
        used_files.extend([path.name] * len(packed))
        if groups_lookup:
            subject = groups_lookup.get(base_clip_key(path), "unknown")
            subjects.extend([subject] * len(packed))

    if not sequences:
        raise ValueError("no sequences were produced; check the data directory and labels")

    return np.concatenate(sequences, axis=0), labels, subjects, used_files


# ---------------------------------------------------------------------------
# Torch datasets
# ---------------------------------------------------------------------------
class SequenceDataset(Dataset):
    """Sequences with light on-the-fly augmentation.

    The arrays are kept as NumPy and converted per item. This keeps memory flat
    for large caches: slicing the tensor per fold would duplicate the whole
    corpus, which matters for 4x-upsampled datasets (hundreds of thousands of
    sequences).
    """

    def __init__(
        self,
        sequences: np.ndarray,
        labels: np.ndarray,
        augment: bool = False,
        seed: Optional[int] = None,
        indices: Optional[np.ndarray] = None,
    ) -> None:
        self.sequences = np.asarray(sequences, dtype=np.float32)
        if not self.sequences.flags.writeable:
            self.sequences = self.sequences.copy()
        self.labels = np.asarray(labels, dtype=np.int64)
        self.indices = None if indices is None else np.asarray(indices, dtype=np.int64)
        self.augment = augment
        self.generator = None
        if seed is not None:
            self.generator = torch.Generator().manual_seed(seed)

    def __len__(self) -> int:
        return int(len(self.indices) if self.indices is not None else len(self.sequences))

    def __getitem__(self, index: int):
        row = int(self.indices[index]) if self.indices is not None else index
        sequence = torch.from_numpy(self.sequences[row])
        if self.augment:
            sequence = self._augment(sequence)
        return sequence, int(self.labels[row])

    def _rand(self) -> float:
        return float(torch.rand(1, generator=self.generator).item())

    def _augment(self, sequence: torch.Tensor) -> torch.Tensor:
        sequence = sequence.clone()
        time_channel, features = sequence[:, :1], sequence[:, 1:]

        if self._rand() < 0.5:
            features = features + torch.randn(features.shape, generator=self.generator) * 0.01
        if self._rand() < 0.5:
            scale = 0.95 + self._rand() * 0.1
            features = features * scale
        if self._rand() < 0.3:
            length = int(torch.randint(1, 4, (1,), generator=self.generator).item())
            start = int(
                torch.randint(0, max(1, features.shape[0] - length), (1,), generator=self.generator).item()
            )
            features[start : start + length, :] = 0.0

        return torch.cat([time_channel, features], dim=1)


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
def build_head(in_dim: int, n_classes: int, config: ModelConfig) -> nn.Sequential:
    first, second, third = config.head_dims
    return nn.Sequential(
        nn.Linear(in_dim, first),
        nn.LayerNorm(first),
        nn.ReLU(),
        nn.Dropout(config.dropout),
        nn.Linear(first, second),
        nn.LayerNorm(second),
        nn.ReLU(),
        nn.Dropout(config.dropout),
        nn.Linear(second, third),
        nn.LayerNorm(third),
        nn.ReLU(),
        nn.Linear(third, n_classes),
    )


try:  # optional compiled kernels
    from mamba_ssm import Mamba

    MAMBA_AVAILABLE = True
except ImportError:  # pragma: no cover
    Mamba = None  # type: ignore[assignment]
    MAMBA_AVAILABLE = False


class BiMambaBlock(nn.Module):
    """Residual bidirectional Mamba block."""

    def __init__(self, d_model: int, config: ModelConfig) -> None:
        super().__init__()
        if not MAMBA_AVAILABLE:
            raise ImportError(
                "mamba_ssm is not installed. Use --backbone gru, or install the "
                "CUDA build of PyTorch plus causal-conv1d and mamba-ssm."
            )
        self.forward_mamba = Mamba(
            d_model=d_model, d_state=config.d_state, d_conv=config.d_conv, expand=config.expand
        )
        self.backward_mamba = Mamba(
            d_model=d_model, d_state=config.d_state, d_conv=config.d_conv, expand=config.expand
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        forward = self.forward_mamba(x)
        backward = torch.flip(self.backward_mamba(torch.flip(x, dims=[1])), dims=[1])
        return self.norm(x + forward + backward)


class BiMambaClassifier(nn.Module):
    def __init__(self, input_dim: int, n_classes: int, config: ModelConfig) -> None:
        super().__init__()
        self.proj_in = nn.Linear(input_dim, config.d_model)
        self.layers = nn.ModuleList(
            [BiMambaBlock(config.d_model, config) for _ in range(config.n_layers)]
        )
        self.head = build_head(config.d_model, n_classes, config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj_in(x)
        for layer in self.layers:
            x = layer(x)
        return self.head(x.mean(dim=1))


class GRUClassifier(nn.Module):
    """Bidirectional GRU with the same projection and head as BiMamba.

    ``gru_hidden`` is half of ``d_model`` so the concatenated directions have
    the same width as the BiMamba output (96 by default).
    """

    def __init__(self, input_dim: int, n_classes: int, config: ModelConfig) -> None:
        super().__init__()
        self.proj_in = nn.Linear(input_dim, config.d_model)
        self.gru = nn.GRU(
            input_size=config.d_model,
            hidden_size=config.gru_hidden,
            num_layers=config.gru_layers,
            batch_first=True,
            bidirectional=True,
            dropout=config.dropout if config.gru_layers > 1 else 0.0,
        )
        self.norm = nn.LayerNorm(2 * config.gru_hidden)
        self.head = build_head(2 * config.gru_hidden, n_classes, config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj_in(x)
        x, _ = self.gru(x)
        return self.head(self.norm(x).mean(dim=1))


class GRUAttentionClassifier(nn.Module):
    """Bidirectional GRU with additive attention pooling.

    Same encoder as :class:`GRUClassifier`; the only change is that the 32 steps
    are combined with a learned softmax weighting instead of a plain mean. This
    isolates the effect of attention pooling without the multi-head block of the
    LSTM model.
    """

    def __init__(self, input_dim: int, n_classes: int, config: ModelConfig) -> None:
        super().__init__()
        self.proj_in = nn.Linear(input_dim, config.d_model)
        self.gru = nn.GRU(
            input_size=config.d_model,
            hidden_size=config.gru_hidden,
            num_layers=config.gru_layers,
            batch_first=True,
            bidirectional=True,
            dropout=config.dropout if config.gru_layers > 1 else 0.0,
        )
        self.norm = nn.LayerNorm(2 * config.gru_hidden)
        self.pool_score = nn.Linear(2 * config.gru_hidden, 1)
        self.head = build_head(2 * config.gru_hidden, n_classes, config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj_in(x)
        x, _ = self.gru(x)
        x = self.norm(x)
        scores = torch.tanh(self.pool_score(x)).squeeze(-1)
        weights = torch.softmax(scores, dim=1).unsqueeze(-1)
        return self.head((x * weights).sum(dim=1))


class MultiHeadAttentionPooling(nn.Module):
    """Pool a sequence with a learned query and several attention heads.

    Each head can specialise on a different temporal pattern; the query is
    shared across the batch and learned end-to-end.
    """

    def __init__(self, dim: int, heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        if heads < 1 or dim % heads != 0:
            raise ValueError(f"dim={dim} must be divisible by heads={heads}")
        self.dim = dim
        self.heads = heads
        self.query = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        self.attention = nn.MultiheadAttention(
            embed_dim=dim, num_heads=heads, dropout=dropout, batch_first=True
        )
        self.norm = nn.LayerNorm(dim)

    def forward(self, sequence: torch.Tensor) -> torch.Tensor:
        query = self.query.expand(sequence.size(0), -1, -1)
        pooled, _ = self.attention(query, sequence, sequence, need_weights=False)
        return self.norm(pooled.squeeze(1))


class BiGRUMHAP(nn.Module):
    """Bidirectional GRU with multi-head attention pooling.

    This is the encoder behind the ``gru_mhap`` results in the transfer study:
    projection -> BiGRU -> LayerNorm -> learned-query multi-head attention
    pooling -> the shared four-layer MLP head.
    """

    def __init__(self, input_dim: int, n_classes: int, config: ModelConfig) -> None:
        super().__init__()
        self.proj_in = nn.Linear(input_dim, config.d_model)
        self.gru = nn.GRU(
            input_size=config.d_model,
            hidden_size=config.gru_hidden,
            num_layers=config.gru_layers,
            batch_first=True,
            bidirectional=True,
            dropout=config.dropout if config.gru_layers > 1 else 0.0,
        )
        pooled_dim = 2 * config.gru_hidden
        self.norm = nn.LayerNorm(pooled_dim)
        self.pool = MultiHeadAttentionPooling(
            pooled_dim, config.attention_heads, config.dropout
        )
        self.head = build_head(pooled_dim, n_classes, config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj_in(x)
        x, _ = self.gru(x)
        return self.head(self.pool(self.norm(x)))


class AttentionBlock(nn.Module):
    """Post-norm self-attention plus feed-forward block (paper 2 layout).

    ``out = LayerNorm(x + MHA(x))`` followed by
    ``out = LayerNorm(out + FFN(out))``. The Keras implementation in the
    original LSTM paper used exactly this residual ordering.
    """

    def __init__(self, dim: int, heads: int, ffn_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.attention = nn.MultiheadAttention(
            embed_dim=dim, num_heads=heads, dropout=dropout, batch_first=True
        )
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, ffn_dim),
            nn.ReLU(),
            nn.Linear(ffn_dim, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attended, _ = self.attention(x, x, x, need_weights=False)
        x = self.norm1(x + attended)
        return self.norm2(x + self.ffn(x))


class LSTMAttentionClassifier(nn.Module):
    """The paper-2 encoder, reimplemented in PyTorch.

    Input -> LSTM(``lstm_units``) -> self-attention block -> additive attention
    pooling -> the shared four-layer MLP head. The original Keras model used a
    single dense output layer; the shared head is used here so that the
    comparison with GRU and BiMamba isolates the temporal encoder.
    """

    def __init__(self, input_dim: int, n_classes: int, config: ModelConfig) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=config.lstm_units,
            batch_first=True,
            bidirectional=False,
        )
        self.attention = AttentionBlock(
            config.lstm_units, config.attention_heads, config.attention_ffn
        )
        self.pool_score = nn.Linear(config.lstm_units, 1)
        self.head = build_head(config.lstm_units, n_classes, config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x, _ = self.lstm(x)
        x = self.attention(x)
        scores = torch.tanh(self.pool_score(x)).squeeze(-1)
        weights = torch.softmax(scores, dim=1).unsqueeze(-1)
        pooled = (x * weights).sum(dim=1)
        return self.head(pooled)


def build_model(input_dim: int, n_classes: int, config: ModelConfig) -> nn.Module:
    config.validate()
    if config.backbone == "bimamba":
        return BiMambaClassifier(input_dim, n_classes, config)
    if config.backbone == "lstm_attn":
        return LSTMAttentionClassifier(input_dim, n_classes, config)
    if config.backbone == "gru_attn":
        return GRUAttentionClassifier(input_dim, n_classes, config)
    if config.backbone == "gru_mhap":
        return BiGRUMHAP(input_dim, n_classes, config)
    return GRUClassifier(input_dim, n_classes, config)


# ---------------------------------------------------------------------------
# Metrics and training
# ---------------------------------------------------------------------------
def compute_metrics(y_true: Sequence[int], y_pred: Sequence[int]) -> Dict[str, float]:
    """Accuracy, UAR (macro recall) and weighted F1."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "uar": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "n": int(len(y_true)),
    }


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def train_one_epoch(model, loader, optimizer, criterion, device) -> Tuple[float, float]:
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0
    for features, targets in loader:
        features, targets = features.to(device), targets.to(device)
        optimizer.zero_grad()
        logits = model(features)
        loss = criterion(logits, targets)
        loss.backward()
        optimizer.step()
        total_loss += float(loss.item()) * len(targets)
        correct += int((logits.argmax(1) == targets).sum())
        total += len(targets)
    return total_loss / max(1, total), correct / max(1, total)


@torch.no_grad()
def evaluate(model, loader, criterion, device) -> Tuple[float, Dict[str, float], np.ndarray, np.ndarray]:
    model.eval()
    total_loss = 0.0
    total = 0
    predictions: List[np.ndarray] = []
    targets_all: List[np.ndarray] = []
    for features, targets in loader:
        features, targets = features.to(device), targets.to(device)
        logits = model(features)
        total_loss += float(criterion(logits, targets).item()) * len(targets)
        predictions.append(logits.argmax(1).cpu().numpy())
        targets_all.append(targets.cpu().numpy())
        total += len(targets)
    y_pred = np.concatenate(predictions)
    y_true = np.concatenate(targets_all)
    return total_loss / max(1, total), compute_metrics(y_true, y_pred), y_pred, y_true


@dataclass
class FitResult:
    best_epoch: int
    best_score: float
    best_metrics: Optional[Dict[str, float]]
    history: List[Dict[str, float]] = field(default_factory=list)
    best_state: Optional[Dict[str, torch.Tensor]] = None
    best_predictions: Optional[np.ndarray] = None
    best_targets: Optional[np.ndarray] = None


def fit(
    model,
    train_loader,
    val_loader,
    device,
    epochs: int = 30,
    patience: int = 7,
    lr: float = 1e-4,
    weight_decay: float = 0.05,
    monitor: str = "uar",
    fixed_epochs: bool = False,
) -> FitResult:
    """Train with cosine annealing.

    With ``fixed_epochs`` the loop always runs ``epochs`` iterations and the
    reported metrics are those of the last epoch. This avoids selecting a
    checkpoint on a validation split that may be too small to be stable.
    """
    if monitor not in ("uar", "f1", "accuracy", "loss"):
        raise ValueError("monitor must be uar, f1, accuracy or loss")

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss()

    best_score = float("-inf")
    best_epoch = 0
    best_metrics: Optional[Dict[str, float]] = None
    best_state: Optional[Dict[str, torch.Tensor]] = None
    best_predictions: Optional[np.ndarray] = None
    best_targets: Optional[np.ndarray] = None
    history: List[Dict[str, float]] = []
    stale = 0

    for epoch in range(1, epochs + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, metrics, predictions, targets = evaluate(model, val_loader, criterion, device)
        scheduler.step()

        score = {
            "loss": -val_loss,
            "accuracy": metrics["accuracy"],
            "f1": metrics["f1_weighted"],
            "uar": metrics["uar"],
        }[monitor]
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_accuracy": train_acc,
                "val_loss": val_loss,
                "val_accuracy": metrics["accuracy"],
                "val_uar": metrics["uar"],
                "val_f1_weighted": metrics["f1_weighted"],
            }
        )

        if fixed_epochs:
            best_score = score
            best_epoch = epoch
            best_metrics = metrics
            best_state = copy.deepcopy(model.state_dict())
            best_predictions = predictions
            best_targets = targets
        elif score > best_score:
            best_score = score
            best_epoch = epoch
            best_metrics = metrics
            best_state = copy.deepcopy(model.state_dict())
            best_predictions = predictions
            best_targets = targets
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break

    return FitResult(
        best_epoch=best_epoch,
        best_score=best_score,
        best_metrics=best_metrics,
        history=history,
        best_state=best_state,
        best_predictions=best_predictions,
        best_targets=best_targets,
    )


# ---------------------------------------------------------------------------
# Checkpoints and inference
# ---------------------------------------------------------------------------
def build_metadata(
    classes: Sequence[str],
    input_dim: int,
    preprocess: PreprocessConfig,
    model_config: ModelConfig,
    extra: Optional[Dict] = None,
) -> Dict:
    metadata = {
        "tool_version": __version__,
        "classes": list(classes),
        "input_dim": int(input_dim),
        "preprocess": asdict(preprocess),
        "model": asdict(model_config),
    }
    if extra:
        metadata.update(extra)
    return metadata


def save_checkpoint(path: str | Path, model: nn.Module, metadata: Dict) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "metadata": metadata}, path)
    return path


def load_checkpoint(path: str | Path) -> Tuple[Dict[str, torch.Tensor], Dict]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"checkpoint not found: {path}")
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:  # torch < 2.0 has no weights_only argument
        payload = torch.load(path, map_location="cpu")
    except Exception as error:
        raise ValueError(
            f"could not load {path} safely: its metadata contains non-primitive objects. "
            "Re-save it with this toolkit (train.py writes JSON-safe metadata)."
        ) from error
    if not isinstance(payload, dict) or "state_dict" not in payload:
        raise ValueError(f"{path} is not a checkpoint produced by this toolkit")
    return payload["state_dict"], payload.get("metadata", {})


def metadata_to_configs(metadata: Dict) -> Tuple[PreprocessConfig, ModelConfig]:
    preprocess = PreprocessConfig(**metadata["preprocess"])
    preprocess.validate()
    model_config = ModelConfig(**metadata["model"])
    return preprocess, model_config


@torch.no_grad()
def predict_probabilities(
    model: nn.Module,
    sequences: np.ndarray,
    device,
    batch_size: int = 32,
) -> np.ndarray:
    model.eval()
    dataset = SequenceDataset(sequences, np.zeros(len(sequences), dtype=int))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    probabilities: List[np.ndarray] = []
    for features, _ in loader:
        logits = model(features.to(device))
        probabilities.append(torch.softmax(logits, dim=1).cpu().numpy())
    return np.concatenate(probabilities, axis=0)


def classification_report_text(
    y_true: Sequence[int], y_pred: Sequence[int], classes: Sequence[str]
) -> str:
    return classification_report(
        y_true, y_pred, labels=list(range(len(classes))), target_names=list(classes), zero_division=0
    )


def dump_json(path: str | Path, payload: Dict) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path
