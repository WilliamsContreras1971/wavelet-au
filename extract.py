"""AU, gaze and valence/arousal extraction with main-face selection.

This module is the extraction stage of the Wavelet-AU BiMamba pipeline.  It runs
Py-Feat ``Detectorv2`` over videos and writes one CSV per subject (tracked mode)
or a single frame-averaged CSV (compatibility mode).  The exported columns are
the 20 standard action units produced by ``Detectorv2`` plus gaze pitch/yaw/angle
and the valence/arousal estimates:

``frame, AU01, ..., AU43, gaze_pitch, gaze_yaw, gaze_angle, valence, arousal``

Main-face selection
-------------------
Automatic detectors frequently return several faces per frame: reflections,
extras in group shots, faces printed on posters, or the tiny portrait of the
subject in a photo-of-a-photo.  Treating all of them as separate subjects
pollutes the temporal signal that the Wavelet + BiMamba classifier consumes.
Two complementary filters therefore select the main face:

1. **Minimum face-area ratio** (``ExtractionConfig.min_face_ratio``): a
   detection is kept only when its bounding-box area is at least a fraction of
   the processed frame area.  The default ``0.05`` means "the face must cover at
   least 5% of the frame"; small background faces and distant portraits are
   discarded before tracking.  Set it to ``0`` to disable the filter.
2. **IoU tracking** (``ExtractionConfig.iou_threshold`` /
   ``max_lost_frames``): surviving detections are linked across frames by
   bounding-box Intersection-over-Union (greedy matching), which gives stable
   subject IDs and tolerates short occlusions through a "lost" grace period.

Both stages are deterministic and preserve the numeric behaviour of the
original research script.  Py-Feat is an optional dependency: importing this
module never imports it, and a clear :class:`ImportError` is raised only when a
detector is actually built.
"""

from __future__ import annotations

import argparse
import gc
import glob
import logging
import os
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Sequence

# Must be set before torch initialises its CUDA allocator.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

__version__ = "0.1.0"

if TYPE_CHECKING:  # pragma: no cover - typing only
    from feat import Detectorv2

# Py-Feat is optional at import time.  The error is stored and re-raised when
# extraction actually needs the detector, so data/plotting utilities can be
# imported in environments without py-feat.
_FEAT_IMPORT_ERROR: Exception | None = None
try:  # pragma: no cover - exercised only when py-feat is installed
    from feat import Detectorv2
except ImportError as exc:  # pragma: no cover - depends on the environment
    Detectorv2 = None  # type: ignore[assignment]
    _FEAT_IMPORT_ERROR = exc

LOGGER = logging.getLogger(__name__)
LOGGER.addHandler(logging.NullHandler())

#: The 20 standard Py-Feat ``Detectorv2`` action units, in export order.
STANDARD_AU_COLUMNS: tuple[str, ...] = (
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
)

#: Gaze and affect columns produced by ``Detectorv2`` and appended to the AUs.
EXTRA_FEATURE_COLUMNS: tuple[str, ...] = (
    "gaze_pitch",
    "gaze_yaw",
    "gaze_angle",
    "valence",
    "arousal",
)

#: Candidate time columns, in the original discovery order.
_TIME_COLUMN_CANDIDATES: tuple[str, ...] = (
    "frame",
    "approx_time",
    "time",
    "timestamp",
)

#: Video glob patterns scanned in directory mode.
_VIDEO_PATTERNS: tuple[str, ...] = (
    "*.avi",
    "*.mp4",
    "*.mkv",
    "*.mov",
    "*.webm",
    "*.flv",
)

#: Fallback frame area (720 x 960) used when the processed size is unknown.
_FALLBACK_FRAME_AREA = 691_200

#: Network input sizes must be a multiple of 16 (RetinaFace requirement).
_SIZE_MULTIPLE = 16

#: Mean AU intensity above which an AU is highlighted in the diagnostic chart.
_AU_ACTIVITY_THRESHOLD = 0.3


@dataclass
class ExtractionConfig:
    """Tunable parameters for a Py-Feat extraction run.

    Attributes:
        skip_frames: Keep every ``skip_frames``-th frame (the detector's
            ``skip_frames`` argument; the original default is 1).
        batch_size: Initial inference batch size (default 32).
        min_batch_size: Lower bound of the out-of-memory batch-size fallback
            (default 1).  The batch is halved until the minimum is reached.
        target_height: Height of the resized network input (default 720).  The
            width follows the video aspect ratio.
        max_output_width: Upper bound for the adaptive input width (default
            1920 pixels) to avoid GPU out-of-memory errors on wide videos.
        iou_threshold: Minimum IoU for two detections to be the same subject
            (default 0.3).
        max_lost_frames: Grace period, in frames, for a temporarily lost track
            before its ID is retired (default 5).
        min_face_ratio: Minimum face bounding-box area as a fraction of the
            frame area (default 0.05 = 5%).  Detections below the threshold are
            removed before tracking; ``0`` disables the filter.
        device: ``"cuda"``, ``"mps"``, ``"cpu"``, ``"auto"`` or ``None`` to
            auto-detect the best available device.
        no_tracking: When true, disable IoU tracking and average all faces per
            frame into a single CSV (the legacy behaviour).
        no_charts: When true (the default), do not create diagnostic PNGs.
            Charts are opt-in and require matplotlib.
        verbose: Log the empirical face-area ratio distribution before
            filtering.
    """

    skip_frames: int = 1
    batch_size: int = 32
    min_batch_size: int = 1
    target_height: int = 720
    max_output_width: int = 1920
    iou_threshold: float = 0.3
    max_lost_frames: int = 5
    min_face_ratio: float = 0.05
    device: str | None = None
    no_tracking: bool = False
    no_charts: bool = True
    verbose: bool = False

    def __post_init__(self) -> None:
        """Validate configuration values early, before a model is loaded."""
        if self.skip_frames < 0:
            raise ValueError("skip_frames must be non-negative")
        if self.batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        if self.min_batch_size < 1:
            raise ValueError("min_batch_size must be at least 1")
        if self.target_height < 1:
            raise ValueError("target_height must be positive")
        if self.max_output_width < 1:
            raise ValueError("max_output_width must be positive")
        if not 0.0 <= self.iou_threshold <= 1.0:
            raise ValueError("iou_threshold must be between 0 and 1")
        if self.max_lost_frames < 0:
            raise ValueError("max_lost_frames must be non-negative")
        if self.min_face_ratio < 0.0:
            raise ValueError("min_face_ratio must be non-negative")


# ---------------------------------------------------------------------------
# Device helpers
# ---------------------------------------------------------------------------


def detect_device() -> str:
    """Return the fastest available torch device (``cuda``, ``mps`` or ``cpu``)."""
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        gpu_memory_gib = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        LOGGER.info("GPU detected: %s (%.1f GiB)", gpu_name, gpu_memory_gib)
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        LOGGER.info("Apple Silicon detected; using 'mps'.")
        return "mps"
    LOGGER.warning("No accelerated GPU detected; using 'cpu'.")
    return "cpu"


def _resolve_device(device: str | None) -> str:
    """Resolve ``None``/``"auto"`` to a concrete device and validate the rest."""
    if device is None or device.lower() == "auto":
        return detect_device()
    resolved = device.lower()
    if resolved not in {"cuda", "mps", "cpu"}:
        raise ValueError(
            f"Unsupported device {device!r}; expected 'auto', 'cuda', 'mps' or 'cpu'."
        )
    return resolved


def log_vram_summary() -> None:
    """Log allocated/reserved CUDA memory, if CUDA is available."""
    if not torch.cuda.is_available():
        return
    allocated = torch.cuda.memory_allocated(0) / (1024**3)
    reserved = torch.cuda.memory_reserved(0) / (1024**3)
    total = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    free_approx = total - reserved
    LOGGER.info(
        "    VRAM: %.2f GiB alloc / %.2f GiB reserved / ~%.2f GiB free of %.1f GiB",
        allocated,
        reserved,
        free_approx,
        total,
    )


def _require_feat() -> None:
    """Raise a descriptive error when py-feat is not installed."""
    if Detectorv2 is None:
        raise ImportError(
            "Py-Feat is required for feature extraction but is not installed in "
            "this environment. Install it with: pip install 'py-feat>=2.0.0'"
        ) from _FEAT_IMPORT_ERROR


def _build_detector(device: str) -> Detectorv2:
    """Instantiate ``Detectorv2`` on an already resolved device."""
    _require_feat()
    started = time.time()
    detector = Detectorv2(device=device)
    if device == "cuda":
        torch.cuda.empty_cache()
    LOGGER.info("Model loaded in %.2fs", time.time() - started)
    log_vram_summary()
    return detector


def build_detector(device: str | None = None) -> Detectorv2:
    """Create a Py-Feat ``Detectorv2`` for the requested or auto-detected device.

    Args:
        device: ``"cuda"``, ``"mps"``, ``"cpu"``, ``"auto"`` or ``None``.

    Raises:
        ImportError: If py-feat is not installed.
        ValueError: If an unsupported device name is given.
    """
    return _build_detector(_resolve_device(device))


# ---------------------------------------------------------------------------
# IoU face tracker
# ---------------------------------------------------------------------------


def compute_iou(box1: Sequence[float], box2: Sequence[float]) -> float:
    """Compute Intersection-over-Union of two ``(x, y, w, h)`` boxes."""
    x1, y1, w1, h1 = box1
    x2, y2, w2, h2 = box2

    xa1, ya1, xa2, ya2 = x1, y1, x1 + w1, y1 + h1
    xb1, yb1, xb2, yb2 = x2, y2, x2 + w2, y2 + h2

    inter_w = max(0.0, min(xa2, xb2) - max(xa1, xb1))
    inter_h = max(0.0, min(ya2, yb2) - max(ya1, yb1))
    inter_area = inter_w * inter_h

    area1 = w1 * h1
    area2 = w2 * h2
    union_area = area1 + area2 - inter_area

    return inter_area / union_area if union_area > 0 else 0.0


class IOUFaceTracker:
    """Assign consistent subject IDs to detections using IoU matching.

    Supports multiple faces per frame, greedy matching by descending IoU, and a
    grace period during which an unmatched track is kept alive for
    ``max_lost`` frames before being retired.
    """

    def __init__(
        self,
        iou_threshold: float = 0.3,
        max_lost: int = 5,
    ) -> None:
        self.iou_threshold = iou_threshold
        self.max_lost = max_lost
        self.tracks: dict[int, dict[str, Any]] = {}
        self.next_id = 0

    def update(self, bboxes: Sequence[tuple[float, float, float, float]]) -> list[int]:
        """Advance the tracker by one frame and return one track ID per box.

        Args:
            bboxes: Detections for the current frame as ``(x, y, w, h)`` boxes.

        Returns:
            Track IDs in the same order as ``bboxes``.
        """
        if not bboxes:
            for track_id in list(self.tracks):
                self.tracks[track_id]["lost"] += 1
                if self.tracks[track_id]["lost"] > self.max_lost:
                    del self.tracks[track_id]
            return []

        n_detections = len(bboxes)
        track_ids = list(self.tracks.keys())
        n_tracks = len(track_ids)
        result: list[int | None] = [None] * n_detections

        if n_tracks > 0:
            iou_matrix = np.zeros((n_detections, n_tracks))
            track_bboxes = [self.tracks[track_id]["bbox"] for track_id in track_ids]
            for detection_index in range(n_detections):
                for track_index in range(n_tracks):
                    iou_matrix[detection_index, track_index] = compute_iou(
                        bboxes[detection_index], track_bboxes[track_index]
                    )

            assigned_detections: set[int] = set()
            assigned_tracks: set[int] = set()
            flat_indices = np.argsort(iou_matrix.ravel())[::-1]

            for flat_index in flat_indices:
                detection_index, track_index = divmod(int(flat_index), n_tracks)
                if (
                    detection_index in assigned_detections
                    or track_index in assigned_tracks
                ):
                    continue
                if iou_matrix[detection_index, track_index] >= self.iou_threshold:
                    track_id = track_ids[track_index]
                    result[detection_index] = track_id
                    self.tracks[track_id]["bbox"] = bboxes[detection_index]
                    self.tracks[track_id]["lost"] = 0
                    assigned_detections.add(detection_index)
                    assigned_tracks.add(track_index)

        # Unmatched detections start new tracks.
        for detection_index in range(n_detections):
            if result[detection_index] is None:
                result[detection_index] = self.next_id
                self.tracks[self.next_id] = {
                    "bbox": bboxes[detection_index],
                    "lost": 0,
                }
                self.next_id += 1

        # Age every track that was not matched in this frame.
        matched_track_ids = {track_id for track_id in result if track_id is not None}
        for track_id in list(self.tracks):
            if track_id not in matched_track_ids:
                self.tracks[track_id]["lost"] += 1
                if self.tracks[track_id]["lost"] > self.max_lost:
                    del self.tracks[track_id]

        return [int(track_id) for track_id in result]

    @property
    def n_active_tracks(self) -> int:
        """Number of tracks matched in the most recent frame."""
        return len([track for track in self.tracks.values() if track["lost"] == 0])

    @property
    def n_total_subjects(self) -> int:
        """Total number of IDs ever created by the tracker."""
        return self.next_id


# ---------------------------------------------------------------------------
# Bounding-box discovery
# ---------------------------------------------------------------------------


def _find_time_column(
    df: pd.DataFrame,
    candidates: Sequence[str] = _TIME_COLUMN_CANDIDATES,
) -> str | None:
    """Return the first available time/frame column, or ``None``."""
    for candidate in candidates:
        if candidate in df.columns:
            return candidate
    return None


def discover_bbox_columns(
    df: pd.DataFrame,
) -> (
    tuple[str, str, str, str]
    | tuple[str, str, str, str, list[str], list[str]]
    | None
):
    """Locate the bounding-box representation used by a Py-Feat DataFrame.

    The following strategies are tried in order:

    1. Columns whose name contains ``rect`` (``FaceRectX``, ``FaceRectY``,
       ``FaceRectW``, ``FaceRectH``).
    2. Columns whose name contains ``bbox`` (the first four are used).
    3. Landmark columns ``x_0..x_N`` / ``y_0..y_N`` (returned as a six-item
       tuple whose last two items are the landmark column names).

    Returns:
        A four- or six-item column descriptor, or ``None`` when no usable
        bounding-box information exists.
    """
    lower_columns = {column: str(column).lower() for column in df.columns}

    rect_columns = [column for column in df.columns if "rect" in lower_columns[column]]
    if rect_columns:
        col_x = col_y = col_w = col_h = None
        for column in rect_columns:
            lower = lower_columns[column]
            if lower.endswith("x"):
                col_x = column
            elif lower.endswith("y"):
                col_y = column
            elif lower.endswith("w") or "width" in lower:
                col_w = column
            elif lower.endswith("h") or "height" in lower:
                col_h = column
        if col_x and col_y and col_w and col_h:
            return col_x, col_y, col_w, col_h

    bbox_columns = [column for column in df.columns if "bbox" in lower_columns[column]]
    if len(bbox_columns) >= 4:
        return bbox_columns[0], bbox_columns[1], bbox_columns[2], bbox_columns[3]

    x_columns = sorted(
        (column for column in df.columns if re.match(r"^x_\d+$", str(column))),
        key=lambda column: int(str(column).split("_")[1]),
    )
    y_columns = sorted(
        (column for column in df.columns if re.match(r"^y_\d+$", str(column))),
        key=lambda column: int(str(column).split("_")[1]),
    )
    if x_columns and y_columns and len(x_columns) == len(y_columns):
        return (
            "__landmarks_x__",
            "__landmarks_y__",
            "__landmarks_w__",
            "__landmarks_h__",
            x_columns,
            y_columns,
        )

    return None


def get_bbox_from_row(
    row: pd.Series,
    bbox_info: tuple,
) -> tuple[float, float, float, float] | None:
    """Extract ``(x, y, w, h)`` for one detection row."""
    if bbox_info is None:
        return None

    if bbox_info[0] == "__landmarks_x__":
        _, _, _, _, x_columns, y_columns = bbox_info
        xs = row[x_columns].values.astype(float)
        ys = row[y_columns].values.astype(float)
        x_min, x_max = np.nanmin(xs), np.nanmax(xs)
        y_min, y_max = np.nanmin(ys), np.nanmax(ys)
        return (x_min, y_min, x_max - x_min, y_max - y_min)

    col_x, col_y, col_w, col_h = bbox_info
    try:
        return (
            float(row[col_x]),
            float(row[col_y]),
            float(row[col_w]),
            float(row[col_h]),
        )
    except (KeyError, ValueError, TypeError):
        return None


# ---------------------------------------------------------------------------
# Tracking + main-face filter
# ---------------------------------------------------------------------------


def track_faces_iou(
    df: pd.DataFrame,
    iou_threshold: float = 0.3,
    max_lost: int = 5,
    min_face_ratio: float = 0.05,
    verbose: bool = False,
    frame_area_ref: float | None = None,
) -> pd.DataFrame | None:
    """Filter small faces and assign a tracked ``subject_id`` to every row.

    Args:
        df: Py-Feat detections (one row per face and frame).
        iou_threshold: Minimum IoU for matching a detection to an existing track.
        max_lost: Grace period in frames for a lost track.
        min_face_ratio: Minimum face-area/frame-area ratio; ``0`` disables the
            main-face size filter.
        verbose: Log the empirical ratio distribution before filtering.
        frame_area_ref: Area (pixels) of the processed frame.  When omitted the
            original 720 x 960 fallback is used.

    Returns:
        A copy of ``df`` with ``subject_id`` added and ``_face_ratio`` removed,
        or ``None`` when no trackable bounding boxes/time column exist.
    """
    if df is None or df.empty:
        LOGGER.warning("No detections available for tracking.")
        return None

    frame_column = _find_time_column(df)
    if frame_column is None:
        LOGGER.warning("No 'frame' column found; skipping tracking.")
        return None

    bbox_info = discover_bbox_columns(df)
    if bbox_info is None:
        LOGGER.warning("No bounding-box columns found; skipping tracking.")
        LOGGER.warning("    Columns containing 'rect' or 'bbox': none")
        LOGGER.warning(
            "    Landmark x_N/y_N columns: %d",
            len(
                [
                    column
                    for column in df.columns
                    if re.match(r"^[xy]_\d+$", str(column))
                ]
            ),
        )
        return None

    if bbox_info[0] == "__landmarks_x__":
        LOGGER.info("    Bounding boxes derived from landmarks (x_N, y_N)")
    else:
        LOGGER.info("    Bounding-box columns: %s", bbox_info)

    # Main-face size filter: drop detections whose bounding-box area is below
    # min_face_ratio of the processed frame area.
    if min_face_ratio > 0:
        if frame_area_ref is None:
            frame_area_ref = _FALLBACK_FRAME_AREA
        frame_area = frame_area_ref
        ratios: list[float] = []
        for row_index in df.index:
            bbox = get_bbox_from_row(df.loc[row_index], bbox_info)
            if bbox is not None and bbox[2] > 0 and bbox[3] > 0:
                ratios.append((bbox[2] * bbox[3]) / frame_area)
            else:
                ratios.append(0.0)

        df = df.copy()
        df["_face_ratio"] = ratios

        if verbose:
            ratios_array = np.array(ratios)
            LOGGER.info(
                "    Face ratios: min=%.4f  median=%.4f  max=%.4f  threshold=%.4f",
                ratios_array.min(),
                np.median(ratios_array),
                ratios_array.max(),
                min_face_ratio,
            )

        n_before = len(df)
        df = df[df["_face_ratio"] >= min_face_ratio].copy()
        n_after = len(df)
        n_filtered = n_before - n_after
        if n_filtered > 0:
            LOGGER.info(
                "    Size filter: %d -> %d detections "
                "(%d small faces removed, <%.0f%% of the frame)",
                n_before,
                n_after,
                n_filtered,
                min_face_ratio * 100,
            )
        else:
            LOGGER.info(
                "    Size filter: unchanged (%d detections, all >=%.0f%%)",
                n_before,
                min_face_ratio * 100,
            )

    tracker = IOUFaceTracker(iou_threshold=iou_threshold, max_lost=max_lost)

    # Assign IDs frame by frame.  Rows are consumed in sorted frame order, which
    # matches the row order produced by Detectorv2 for a video.
    frames_sorted = sorted(df[frame_column].unique())
    subject_ids = np.empty(len(df), dtype=int)
    position = 0

    for frame_value in frames_sorted:
        frame_df = df[df[frame_column] == frame_value].reset_index(drop=True)
        n_detections = len(frame_df)

        bboxes: list[tuple[float, float, float, float]] = []
        for row_index in range(n_detections):
            bbox = get_bbox_from_row(frame_df.iloc[row_index], bbox_info)
            bboxes.append(bbox if bbox is not None else (0.0, 0.0, 0.0, 0.0))

        track_ids = tracker.update(bboxes)
        subject_ids[position : position + n_detections] = track_ids
        position += n_detections

    df_tracked = df.copy()
    df_tracked["subject_id"] = subject_ids

    # Reorder IDs from left to right by the mean x-centre of each subject.
    n_subjects = tracker.n_total_subjects
    x_means: dict[int, float] = {}
    if n_subjects > 1:
        for subject_id in range(n_subjects):
            mask = df_tracked["subject_id"] == subject_id
            x_centres: list[float] = []
            for row_index in df_tracked[mask].index:
                bbox = get_bbox_from_row(df_tracked.loc[row_index], bbox_info)
                if bbox is not None:
                    x_centres.append(bbox[0] + bbox[2] / 2)
            if x_centres:
                x_means[subject_id] = float(np.mean(x_centres))

        if len(x_means) > 1:
            sorted_ids = sorted(x_means, key=x_means.get)
            id_remapping = {
                old_id: new_id for new_id, old_id in enumerate(sorted_ids)
            }
            df_tracked["subject_id"] = df_tracked["subject_id"].map(id_remapping)
            LOGGER.info(
                "    IDs reordered by x position (left -> right): %s", id_remapping
            )

    # Merge spurious IDs: if no frame contains more than one subject, all tracks
    # belong to the same person.
    frames_with_multiple_subjects = (
        df_tracked.groupby(frame_column)["subject_id"].nunique().gt(1).sum()
    )
    if n_subjects > 1 and frames_with_multiple_subjects == 0:
        LOGGER.info(
            "    Merge: no frame has more than one subject -> a single real subject"
        )
        df_tracked["subject_id"] = 0
        n_subjects = 1

    n_active = tracker.n_active_tracks
    LOGGER.info(
        "    Tracking finished: %d subject(s) (%d active tracks at the end)",
        n_subjects,
        n_active,
    )

    for subject_id in range(n_subjects):
        n_frames = int((df_tracked["subject_id"] == subject_id).sum())
        position_label = (
            f"x_mean={x_means.get(subject_id, 0):.0f}px"
            if n_subjects > 1 and subject_id in x_means
            else ""
        )
        size_label = ""
        if "_face_ratio" in df_tracked.columns:
            mask = df_tracked["subject_id"] == subject_id
            mean_ratio = df_tracked.loc[mask, "_face_ratio"].mean()
            size_label = f"size={mean_ratio:.1%}"
        LOGGER.info(
            "       Subject %d: %d detections %s %s",
            subject_id,
            n_frames,
            position_label,
            size_label,
        )

    if "_face_ratio" in df_tracked.columns:
        df_tracked = df_tracked.drop(columns=["_face_ratio"])

    return df_tracked


# ---------------------------------------------------------------------------
# Adaptive input size
# ---------------------------------------------------------------------------


def round_to_multiple(value: float, multiple: int) -> int:
    """Round ``value`` to the nearest multiple of ``multiple``."""
    return int(round(value / multiple) * multiple)


def get_adaptive_output_size(
    video_path: str | os.PathLike[str],
    target_height: int = 720,
    max_width: int = 1920,
) -> tuple[int, int]:
    """Compute the ``(height, width)`` network input for a video.

    The height is fixed to ``target_height`` and the width follows the native
    aspect ratio, rounded to the nearest multiple of 16 (a RetinaFace
    requirement).  A 3:4 fallback is used when the video cannot be opened, and
    the width is capped at ``max_width`` to avoid GPU out-of-memory errors.
    """
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        LOGGER.warning("Could not read resolution; using the 3:4 fallback")
        return (
            target_height,
            round_to_multiple(target_height * 4 / 3, _SIZE_MULTIPLE),
        )

    native_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    native_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    capture.release()

    if native_height == 0 or native_width == 0:
        LOGGER.warning(
            "Invalid resolution (%dx%d); using the 3:4 fallback",
            native_width,
            native_height,
        )
        return (
            target_height,
            round_to_multiple(target_height * 4 / 3, _SIZE_MULTIPLE),
        )

    aspect = native_width / native_height
    width = round_to_multiple(target_height * aspect, _SIZE_MULTIPLE)
    height = target_height

    if width > max_width:
        scale = max_width / width
        width = max_width
        height = round_to_multiple(height * scale, _SIZE_MULTIPLE)

    return height, width


# ---------------------------------------------------------------------------
# Detection
# ---------------------------------------------------------------------------


def _process_video(
    detector: Detectorv2,
    video_path: Path,
    config: ExtractionConfig,
    device: str,
    output_size: tuple[int, int] | None = None,
) -> tuple[pd.DataFrame | None, float, tuple[int, int] | None]:
    """Run ``Detectorv2`` on one video, halving the batch size on CUDA OOM.

    Returns:
        ``(detections, elapsed_seconds, output_size)``, or
        ``(None, 0.0, None)`` on failure.
    """
    if not video_path.exists():
        LOGGER.error("Not found: %s", video_path)
        return None, 0.0, None

    if output_size is None:
        output_size = get_adaptive_output_size(
            video_path, config.target_height, config.max_output_width
        )
    LOGGER.info("  output_size: %dx%d", output_size[0], output_size[1])

    batch_size = config.batch_size
    while batch_size >= config.min_batch_size:
        try:
            started = time.time()
            detections = detector.detect(
                inputs=str(video_path),
                data_type="video",
                batch_size=batch_size,
                skip_frames=config.skip_frames,
                output_size=output_size,
                pin_memory=device == "cuda",
                num_workers=2 if sys.platform != "win32" else 0,
            )
            elapsed = time.time() - started
            n_rows = len(detections)
            fps = n_rows / elapsed if elapsed > 0 else 0.0
            LOGGER.info(
                "  OK %s: %d rows, %.1f FPS (%.2fs, batch=%d)",
                video_path.name,
                n_rows,
                fps,
                elapsed,
                batch_size,
            )
            log_vram_summary()
            return detections, elapsed, output_size

        except torch.cuda.OutOfMemoryError:
            LOGGER.warning("  OOM at batch=%d; reducing batch size...", batch_size)
            gc.collect()
            torch.cuda.empty_cache()
            next_batch_size = max(batch_size // 2, config.min_batch_size)
            if next_batch_size >= batch_size:
                LOGGER.error(
                    "  Out of memory even at the minimum batch size (%d); "
                    "skipping video.",
                    config.min_batch_size,
                )
                return None, 0.0, None
            batch_size = next_batch_size

        except Exception as exc:  # noqa: BLE001 - one bad video must not abort a batch
            LOGGER.error("  Error: %s: %s", type(exc).__name__, exc)
            return None, 0.0, None

    return None, 0.0, None


# ---------------------------------------------------------------------------
# CSV export
# ---------------------------------------------------------------------------


def _target_columns(df: pd.DataFrame) -> list[str]:
    """Return the fixed AU/gaze/valence column order, plus any pose columns."""
    columns = list(STANDARD_AU_COLUMNS) + list(EXTRA_FEATURE_COLUMNS)
    for column in df.columns:
        if "pose" in str(column).lower() and column not in columns:
            columns.append(column)
    return columns


def _export_per_subject(
    df_tracked: pd.DataFrame,
    csv_path: Path,
    video_name: str = "",
) -> list[Path]:
    """Write one CSV per tracked subject (``<video>-1.csv``, ``-2.csv``, ...)."""
    if df_tracked is None or df_tracked.empty:
        LOGGER.warning("  No data to export (%s)", video_name)
        return []

    time_column = _find_time_column(df_tracked)
    target_columns = _target_columns(df_tracked)
    generated: list[Path] = []

    for subject_id in sorted(df_tracked["subject_id"].unique()):
        df_subject = df_tracked[df_tracked["subject_id"] == subject_id].copy()
        existing_columns = [
            column for column in target_columns if column in df_subject.columns
        ]

        subject_time_column = time_column
        if subject_time_column is not None:
            df_out = df_subject[[subject_time_column] + existing_columns].copy()
        else:
            df_out = df_subject[existing_columns].copy()
            df_out.insert(0, "frame", range(len(df_out)))
            subject_time_column = "frame"

        # Fixed schema: missing AU/gaze/affect columns are filled with zeros.
        df_out = df_out.reindex(
            columns=[subject_time_column] + target_columns, fill_value=0.0
        )

        n_before = len(df_out)
        data_columns = [
            column for column in target_columns if column in df_out.columns
        ]
        df_out = (
            df_out.groupby(subject_time_column, sort=True)[data_columns]
            .mean()
            .reset_index()
        )
        n_after = len(df_out)

        subject_path = csv_path.parent / f"{csv_path.stem}-{subject_id + 1}.csv"
        df_out.to_csv(subject_path, index=False)
        generated.append(subject_path)

        multi_face_note = (
            f" [multi-face: {n_before}->{n_after}]" if n_before > n_after else ""
        )
        LOGGER.info(
            "    Subject %s: '%s' (%d rows x %d cols)%s",
            subject_id + 1,
            subject_path.name,
            n_after,
            len(df_out.columns),
            multi_face_note,
        )

    return generated


def _export_averaged(
    detections: pd.DataFrame,
    csv_path: Path,
    video_name: str = "",
) -> Path | None:
    """Write a single CSV averaging all faces per frame (legacy mode)."""
    if detections is None or detections.empty:
        LOGGER.warning("  No data (%s)", video_name)
        return None

    time_column = _find_time_column(detections)
    target_columns = _target_columns(detections)
    existing_columns = [
        column for column in target_columns if column in detections.columns
    ]

    if time_column is not None:
        df_out = detections[[time_column] + existing_columns].copy()
    else:
        df_out = detections[existing_columns].copy()
        df_out.insert(0, "frame", range(len(df_out)))
        time_column = "frame"

    df_out = df_out.reindex(columns=[time_column] + target_columns, fill_value=0.0)

    n_before = len(df_out)
    data_columns = [column for column in target_columns if column in df_out.columns]
    df_out = (
        df_out.groupby(time_column, sort=True)[data_columns].mean().reset_index()
    )
    n_after = len(df_out)

    if n_before > n_after:
        LOGGER.info(
            "    Multi-face: %d -> %d rows (averaged)", n_before, n_after
        )

    df_out.to_csv(csv_path, index=False)
    LOGGER.info(
        "  Averaged CSV: '%s' (%d rows x %d cols)",
        csv_path,
        n_after,
        len(df_out.columns),
    )
    return csv_path


# ---------------------------------------------------------------------------
# Diagnostic charts (optional, matplotlib is imported lazily)
# ---------------------------------------------------------------------------


def _get_pyplot() -> Any:
    """Import matplotlib.pyplot in headless Agg mode, or raise ImportError."""
    try:
        import matplotlib

        matplotlib.use("Agg", force=True)
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError(
            "matplotlib is required to generate charts. Install it with "
            "'pip install matplotlib' or run without charts."
        ) from exc
    return plt


def generate_emotion_chart(
    detections: pd.DataFrame,
    chart_path: str | os.PathLike[str],
) -> None:
    """Plot the temporal evolution of emotion probabilities."""
    plt = _get_pyplot()
    LOGGER.info("  Generating emotion chart...")
    if detections is None or detections.empty:
        LOGGER.warning("    No data.")
        return

    time_column = _find_time_column(
        detections, (*_TIME_COLUMN_CANDIDATES, "video_frame")
    )
    emotion_keywords = (
        "anger",
        "disgust",
        "fear",
        "happiness",
        "sadness",
        "surprise",
        "neutral",
        "joy",
        "contempt",
    )

    emotion_columns: list[str] = []
    for column in detections.columns:
        if str(column).startswith("_"):
            continue
        lower = str(column).lower()
        if any(keyword in lower for keyword in emotion_keywords):
            emotion_columns.append(column)

    if not emotion_columns:
        LOGGER.warning("    No emotion columns found.")
        return

    if time_column is not None:
        plot_columns = [time_column] + emotion_columns
    else:
        plot_columns = list(emotion_columns)

    df_emotions = detections[plot_columns].copy()
    if time_column is None:
        df_emotions.insert(0, "_seq", range(len(df_emotions)))
        time_column = "_seq"

    df_emotions = df_emotions.dropna(subset=emotion_columns, how="all")
    if df_emotions.empty:
        LOGGER.warning("    No valid detections.")
        return

    df_grouped = (
        df_emotions.groupby(time_column)[emotion_columns].mean().reset_index()
    )
    x_values = df_grouped.iloc[:, 0]

    colours = {
        "anger": "#e74c3c",
        "disgust": "#9b59b6",
        "fear": "#34495e",
        "happiness": "#2ecc71",
        "joy": "#2ecc71",
        "sadness": "#3498db",
        "surprise": "#f1c40f",
        "neutral": "#95a5a6",
        "contempt": "#e67e22",
    }

    plt.figure(figsize=(12, 6))
    for emotion in emotion_columns:
        if emotion in df_grouped.columns:
            colour = None
            lower = str(emotion).lower()
            for key, value in colours.items():
                if key in lower:
                    colour = value
                    break
            plt.plot(
                x_values,
                df_grouped[emotion],
                label=emotion,
                linewidth=2,
                color=colour,
            )

    plt.title(
        "Temporal Evolution of Emotions (Py-Feat Detectorv2)",
        fontsize=14,
        fontweight="bold",
        pad=15,
    )
    plt.xlabel("Frame", fontsize=11)
    plt.ylabel("Probability (0.0 - 1.0)", fontsize=11)
    plt.ylim(-0.05, 1.05)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend(loc="upper right", frameon=True, shadow=True)
    plt.tight_layout()
    plt.savefig(str(chart_path), dpi=150)
    plt.close()
    LOGGER.info("    Chart: '%s'", chart_path)


def generate_au_chart(
    detections: pd.DataFrame,
    chart_path: str | os.PathLike[str],
) -> None:
    """Plot AU intensity traces and their per-AU means."""
    plt = _get_pyplot()
    LOGGER.info("  Generating AU chart...")
    if detections is None or detections.empty:
        LOGGER.warning("    No data.")
        return

    time_column = _find_time_column(detections)

    au_columns = list(STANDARD_AU_COLUMNS)
    extra_detected = [
        column
        for column in detections.columns
        if re.match(r"^AU\d+$", str(column).strip())
    ]
    extra_aus = [au for au in extra_detected if au not in STANDARD_AU_COLUMNS]
    if extra_aus:
        au_columns = au_columns + extra_aus

    existing_columns = [
        column for column in au_columns if column in detections.columns
    ]
    if time_column is not None:
        df_aus = detections[[time_column] + existing_columns].copy()
    else:
        df_aus = detections[existing_columns].copy()
        df_aus.insert(0, "_seq", range(len(df_aus)))
        time_column = "_seq"

    df_aus = df_aus.reindex(columns=[time_column] + au_columns, fill_value=0.0)
    df_aus = df_aus.dropna(subset=au_columns, how="all")
    if df_aus.empty:
        LOGGER.warning("    No valid AUs.")
        return

    df_grouped = df_aus.groupby(time_column)[au_columns].mean().reset_index()
    x_values = df_grouped.iloc[:, 0]

    active_aus = [
        au
        for au in au_columns
        if au in df_grouped.columns
        and df_grouped[au].max() > _AU_ACTIVITY_THRESHOLD
    ]

    cmap = plt.get_cmap("tab20")
    n_aus = len(au_columns)
    figure_height = max(8, min(16, 4 + n_aus * 0.4))
    _, (ax_main, ax_bar) = plt.subplots(
        2,
        1,
        figsize=(16, figure_height),
        gridspec_kw={"height_ratios": [3, 1]},
    )

    for index, au in enumerate(au_columns):
        if au in df_grouped.columns:
            colour = cmap(index % 20)
            is_active = au in active_aus
            ax_main.plot(
                x_values,
                df_grouped[au],
                label=au,
                linewidth=2.0 if is_active else 1.0,
                color=colour,
                alpha=0.9 if is_active else 0.35,
                linestyle="-" if is_active else "--",
            )

    ax_main.set_title(
        "Action Units (Py-Feat Detectorv2)",
        fontsize=14,
        fontweight="bold",
        pad=12,
    )
    ax_main.set_xlabel("Frame", fontsize=11)
    ax_main.set_ylabel("Intensity", fontsize=11)
    ax_main.set_ylim(-0.05, 1.05)
    ax_main.grid(True, linestyle="--", alpha=0.4)
    ax_main.legend(
        loc="upper right", ncol=4, frameon=True, shadow=True, fontsize=7
    )

    means = [
        df_grouped[au].mean()
        for au in au_columns
        if au in df_grouped.columns
    ]
    labels = [au for au in au_columns if au in df_grouped.columns]
    bar_colours = [cmap(index % 20) for index in range(len(labels))]

    ax_bar.barh(labels, means, color=bar_colours, alpha=0.8, edgecolor="white")
    ax_bar.set_xlabel("Mean intensity", fontsize=11)
    ax_bar.set_title("Mean intensity per AU", fontsize=12, fontweight="bold")
    ax_bar.set_xlim(0, 1.05)
    ax_bar.grid(True, axis="x", linestyle="--", alpha=0.4)

    for bar, value in zip(ax_bar.patches, means):
        ax_bar.text(
            value + 0.05,
            bar.get_y() + bar.get_height() / 2,
            f"{value:.2f}",
            va="center",
            fontsize=7,
        )

    plt.tight_layout()
    plt.savefig(str(chart_path), dpi=150)
    plt.close()
    LOGGER.info("    Chart: '%s'", chart_path)


# ---------------------------------------------------------------------------
# Per-video extraction pipeline
# ---------------------------------------------------------------------------


@dataclass
class _VideoResult:
    """Book-keeping for one video, used by directory mode."""

    csv_paths: list[Path]
    original_rows: int
    n_subjects: int
    elapsed: float
    tracking_failed: bool
    processed: bool


def _process_and_export(
    config: ExtractionConfig,
    detector: Detectorv2,
    device: str,
    video_path: str | os.PathLike[str],
    output_dir: str | os.PathLike[str],
) -> _VideoResult:
    """Process one video end to end and return the files it produced."""
    video = Path(video_path)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    result = _VideoResult(
        csv_paths=[],
        original_rows=0,
        n_subjects=0,
        elapsed=0.0,
        tracking_failed=False,
        processed=False,
    )

    detections, elapsed, output_size = _process_video(
        detector, video, config, device
    )
    result.elapsed = elapsed
    if detections is None:
        LOGGER.error("Could not process video: %s", video)
        return result

    result.original_rows = len(detections)
    if detections.empty:
        LOGGER.warning("No detections for %s; nothing exported.", video.name)
        return result

    result.processed = True
    csv_path = output / f"{video.stem}.csv"

    if config.no_tracking:
        averaged_path = _export_averaged(detections, csv_path, video.stem)
        result.csv_paths = [averaged_path] if averaged_path is not None else []
    else:
        LOGGER.info(
            "  Applying IoU tracking (threshold=%.2f)...", config.iou_threshold
        )
        frame_area = output_size[0] * output_size[1] if output_size else None
        df_tracked = track_faces_iou(
            detections,
            iou_threshold=config.iou_threshold,
            max_lost=config.max_lost_frames,
            min_face_ratio=config.min_face_ratio,
            verbose=config.verbose,
            frame_area_ref=frame_area,
        )
        if df_tracked is not None:
            result.csv_paths = _export_per_subject(
                df_tracked, csv_path, video.stem
            )
            result.n_subjects = (
                int(df_tracked["subject_id"].nunique())
                if not df_tracked.empty
                else 0
            )
        else:
            LOGGER.warning("  Tracking failed; falling back to frame averaging.")
            averaged_path = _export_averaged(detections, csv_path, video.stem)
            result.csv_paths = [averaged_path] if averaged_path is not None else []
            result.tracking_failed = True

    if not config.no_charts:
        generate_emotion_chart(detections, output / f"{video.stem}_emotions.png")
        generate_au_chart(detections, output / f"{video.stem}_aus.png")

    LOGGER.info(
        "Completed %s: %d CSV file(s)", video.name, len(result.csv_paths)
    )
    return result


def extract_video(
    config: ExtractionConfig,
    detector: Detectorv2,
    video_path: str | os.PathLike[str],
    output_dir: str | os.PathLike[str],
) -> list[Path]:
    """Extract AU/gaze/affect features from a single video.

    Args:
        config: Extraction parameters.
        detector: A detector created with :func:`build_detector`; loading it once
            lets callers reuse it across videos.
        video_path: Input video.
        output_dir: Directory for the generated CSV files (created if needed).

    Returns:
        Paths of the CSV files written.  In tracked mode this is one file per
        subject (``<video>-1.csv``, ``<video>-2.csv``, ...); in averaged mode it
        is a single ``<video>.csv``.  An empty list means no detections or a
        failed run.
    """
    device = _resolve_device(config.device)
    return _process_and_export(
        config, detector, device, video_path, output_dir
    ).csv_paths


def _discover_videos(input_dir: Path) -> list[Path]:
    """Return sorted video paths matching the supported extensions."""
    videos: list[Path] = []
    for pattern in _VIDEO_PATTERNS:
        videos.extend(
            Path(path) for path in glob.glob(os.path.join(str(input_dir), pattern))
        )
    videos.sort()
    return videos


def extract_directory(
    config: ExtractionConfig,
    input_dir: str | os.PathLike[str],
    output_dir: str | os.PathLike[str],
) -> list[Path]:
    """Extract features for every supported video in a directory.

    The detector is loaded once and reused.  A batch-summary CSV
    (``_batch_summary.csv``, with the original schema) is written when at
    least one video was processed.

    Returns:
        Paths of all generated CSV files, including the batch summary when one
        was written.
    """
    source = Path(input_dir)
    output = Path(output_dir)
    videos = _discover_videos(source)

    if not videos:
        LOGGER.error("No videos found in: %s", source)
        return []

    LOGGER.info("%d videos found in: %s", len(videos), source)
    for index, video in enumerate(videos, 1):
        LOGGER.info("   %d. %s", index, video.name)

    device = _resolve_device(config.device)
    LOGGER.info("Loading the model once for %d videos...", len(videos))
    load_started = time.time()
    detector = _build_detector(device)
    load_elapsed = time.time() - load_started

    output.mkdir(parents=True, exist_ok=True)

    batch_started = time.time()
    summary_rows: list[dict[str, Any]] = []
    generated: list[Path] = []
    processed = 0
    failed = 0
    tracking_failures = 0

    for index, video in enumerate(videos, 1):
        LOGGER.info("%s", "-" * 50)
        LOGGER.info("[%d/%d] %s", index, len(videos), video.name)

        result = _process_and_export(config, detector, device, video, output)
        generated.extend(result.csv_paths)

        if result.processed:
            summary_rows.append(
                {
                    "video": video.stem,
                    # Keep the original batch-summary schema for CSV consumers.
                    "rows": result.original_rows,
                    "n_subjects": result.n_subjects,
                    "csvs": ";".join(path.name for path in result.csv_paths),
                    "seconds": round(result.elapsed, 2),
                }
            )
            processed += 1
            if result.tracking_failed:
                tracking_failures += 1
        else:
            failed += 1

        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()

    total_elapsed = time.time() - batch_started

    LOGGER.info("%s", "=" * 64)
    LOGGER.info("  BATCH SUMMARY")
    LOGGER.info("%s", "=" * 64)
    LOGGER.info("  Processed:  %d/%d", processed, len(videos))
    if failed:
        LOGGER.info("  Failed:     %d", failed)
    if tracking_failures:
        LOGGER.info("  Tracking fallbacks: %d", tracking_failures)
    LOGGER.info(
        "  Total time: %.2fs (model load: %.2fs)", total_elapsed, load_elapsed
    )
    LOGGER.info("  Net inference: %.2fs", total_elapsed - load_elapsed)
    LOGGER.info("  CSVs in: %s/", output)
    for row in summary_rows:
        LOGGER.info(
            "    %s: %s subjects, %s", row["video"], row["n_subjects"], row["csvs"]
        )
    LOGGER.info("%s", "=" * 64)

    if summary_rows:
        summary_path = output / "_batch_summary.csv"
        pd.DataFrame(summary_rows).to_csv(summary_path, index=False)
        LOGGER.info("  Summary: '%s'", summary_path)
        generated.append(summary_path)

    return generated


# ---------------------------------------------------------------------------
# Command line interface
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    """Create the command-line argument parser."""
    parser = argparse.ArgumentParser(
        prog="wavelet-au-extract",
        description=(
            "Py-Feat Detectorv2 extraction with IoU tracking and main-face "
            "filtering for the Wavelet-AU BiMamba pipeline."
        ),
    )
    parser.add_argument(
        "input",
        help="Path to a video file or a directory containing videos.",
    )
    parser.add_argument(
        "-o",
        "--output",
        required=True,
        help="Output directory for CSV files (required; no default is assumed).",
    )
    parser.add_argument(
        "--skip-frames",
        type=int,
        default=1,
        help="Keep every N-th frame (default: 1).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Initial inference batch size (default: 32).",
    )
    parser.add_argument(
        "--no-tracking",
        action="store_true",
        help="Disable IoU tracking and average all faces per frame (legacy).",
    )
    parser.add_argument(
        "--iou-threshold",
        type=float,
        default=0.3,
        help="Minimum IoU for face tracking (default: 0.3).",
    )
    parser.add_argument(
        "--max-lost",
        type=int,
        default=5,
        help="Frames a lost track is kept before retirement (default: 5).",
    )
    parser.add_argument(
        "--min-face-ratio",
        type=float,
        default=0.05,
        help=(
            "Minimum face-area/frame-area ratio for main-face selection "
            "(default: 0.05 = 5%%; use 0 to disable)."
        ),
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cuda", "mps", "cpu"),
        default="auto",
        help="Inference device (default: auto).",
    )
    chart_group = parser.add_mutually_exclusive_group()
    chart_group.add_argument(
        "--charts",
        dest="charts",
        action="store_true",
        help="Generate emotion and AU diagnostic charts (requires matplotlib).",
    )
    chart_group.add_argument(
        "--no-charts",
        dest="charts",
        action="store_false",
        help="Do not generate charts (default; kept for CLI compatibility).",
    )
    parser.set_defaults(charts=False)
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Log detailed face-area ratio statistics.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"wavelet-au {__version__}",
    )
    return parser


def _config_from_args(args: argparse.Namespace) -> ExtractionConfig:
    """Translate parsed command-line arguments into an ``ExtractionConfig``."""
    return ExtractionConfig(
        skip_frames=args.skip_frames,
        batch_size=args.batch_size,
        iou_threshold=args.iou_threshold,
        max_lost_frames=args.max_lost,
        min_face_ratio=args.min_face_ratio,
        device=args.device,
        no_tracking=args.no_tracking,
        no_charts=not args.charts,
        verbose=args.verbose,
    )


def main(argv: list[str] | None = None) -> int:
    """Run the extraction CLI.

    Args:
        argv: Optional argument list (defaults to ``sys.argv[1:]``).

    Returns:
        Process exit code: ``0`` on success, ``1`` on input/processing failure,
        ``2`` on invalid configuration.
    """
    parser = _build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    try:
        config = _config_from_args(args)
    except ValueError as exc:
        LOGGER.error("Invalid configuration: %s", exc)
        return 2

    input_path = Path(args.input)
    output_dir = Path(args.output)

    if not input_path.exists():
        LOGGER.error("Input does not exist: %s", input_path)
        return 1

    try:
        if input_path.is_dir():
            generated = extract_directory(config, input_path, output_dir)
            if not generated:
                LOGGER.error("No CSV files were generated in %s", output_dir)
                return 1
            LOGGER.info(
                "Generated %d CSV file(s) in %s", len(generated), output_dir
            )
            return 0

        if input_path.is_file():
            detector = build_detector(config.device)
            generated = extract_video(config, detector, input_path, output_dir)
            if not generated:
                LOGGER.error("No CSV files were generated for %s", input_path)
                return 1
            return 0
    except ImportError as exc:
        LOGGER.error("%s", exc)
        return 1

    LOGGER.error("Input is neither a file nor a directory: %s", input_path)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
