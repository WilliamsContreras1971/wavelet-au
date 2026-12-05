"""Correctness tests for the Wavelet-AU toolkit.

The first four tests are the contract of the repository: the DWT must run along
time, one channel at a time, over a 16-frame window.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import pywt
import torch

from core import (
    ModelConfig,
    PreprocessConfig,
    SequenceDataset,
    build_dataset,
    build_model,
    build_sequences,
    compute_metrics,
    csv_to_sequences,
    extract_features,
    interpolate_akima,
    load_checkpoint,
    packed_dim,
    save_checkpoint,
    wavelet_transform,
)

AUS = [f"AU{index:02d}" for index in range(1, 21)]


def make_window(seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).random((16, 22))


def make_frame_table(n_frames: int = 80, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    frame = {"index": np.arange(n_frames)}
    for column in AUS:
        frame[column] = rng.random(n_frames)
    frame["gaze_pitch"] = rng.normal(0.0, 0.1, n_frames)
    frame["gaze_yaw"] = rng.normal(0.0, 0.1, n_frames)
    frame["gaze_angle"] = rng.random(n_frames)
    frame["valence"] = rng.uniform(-1.0, 1.0, n_frames)
    frame["arousal"] = rng.uniform(-1.0, 1.0, n_frames)
    return pd.DataFrame(frame)


# ---------------------------------------------------------------------------
# Wavelet contract
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("mode", ["periodization", "symmetric"])
def test_temporal_transform_yields_sixteen_coefficients_per_channel(mode: str):
    window = make_window()
    for channel in range(window.shape[1]):
        coefficients = pywt.wavedec(window[:, channel], "db1", level=4, mode=mode)
        assert [len(block) for block in coefficients] == [1, 1, 2, 4, 8]
        assert sum(len(block) for block in coefficients) == 16


@pytest.mark.parametrize("mode", ["periodization", "symmetric"])
def test_inverse_transform_reconstructs_each_channel(mode: str):
    window = make_window(seed=1)
    recovered = np.stack(
        [
            pywt.waverec(pywt.wavedec(window[:, channel], "db1", level=4, mode=mode), "db1", mode=mode)
            for channel in range(window.shape[1])
        ],
        axis=1,
    )
    assert recovered.shape == window.shape
    np.testing.assert_allclose(recovered, window, atol=1e-10)


def test_transform_is_isolated_per_channel():
    """Changing AU01 must not touch the coefficients of any other channel."""
    window = make_window(seed=2)
    config = PreprocessConfig()
    base = wavelet_transform(window, config)

    perturbed = window.copy()
    perturbed[:, 0] += 0.5
    changed = wavelet_transform(perturbed, config)

    difference = np.abs(changed - base).reshape(22, 16)
    assert difference[0].max() > 0
    np.testing.assert_allclose(difference[1:], 0.0, atol=1e-12)


def test_temporal_features_have_353_dimensions():
    config = PreprocessConfig()
    assert packed_dim(22, config) == 352
    features = extract_features(make_window(), config)
    assert features.shape == (352,)

    sequences = build_sequences(
        np.random.default_rng(3).random((200, 22)), np.arange(200) / 120.0, config
    )
    assert sequences.shape[1] == 32
    assert sequences.shape[2] == 353


def test_no_wavelet_baseline_has_the_same_width():
    config = PreprocessConfig(axis="none")
    window = make_window(seed=4)
    assert packed_dim(22, config) == 352
    np.testing.assert_array_equal(wavelet_transform(window, config), window.reshape(-1))


def test_band_selection_reduces_the_feature_width():
    config = PreprocessConfig(bands=("cA4", "cD3", "cD1"))
    # 16-sample channel -> cA4=1, cD3=2, cD1=8 => 11 coefficients per channel
    assert packed_dim(22, config) == 22 * 11
    features = extract_features(make_window(), config)
    assert features.shape == (242,)


def test_band_selection_matches_manual_concatenation():
    window = make_window(seed=7)
    config = PreprocessConfig(bands=("cD4", "cD3", "cD1"))
    features = wavelet_transform(window, config)
    selected = [1, 2, 4]
    manual = []
    for channel in range(window.shape[1]):
        coeffs = pywt.wavedec(window[:, channel], "db1", level=4, mode="periodization")
        manual.append(np.concatenate([coeffs[i] for i in selected]))
    np.testing.assert_allclose(features, np.concatenate(manual))


def test_invalid_band_is_rejected():
    with pytest.raises(ValueError):
        PreprocessConfig(bands=("cA4", "cD9")).validate()


def test_legacy_channel_axis_is_385():
    config = PreprocessConfig(axis="channels")
    assert packed_dim(22, config) == 384
    assert extract_features(make_window(), config).shape == (384,)


def test_level_must_divide_the_window():
    with pytest.raises(ValueError):
        PreprocessConfig(window=15, level=4, axis="temporal").validate()


def test_wavelet_transform_accepts_read_only_input():
    window = make_window(seed=6)
    window.setflags(write=False)
    features = extract_features(window, PreprocessConfig())
    assert features.shape == (352,)
    assert np.isfinite(features).all()


def test_sequence_count_matches_sliding_window_arithmetic():
    config = PreprocessConfig(interp=1)
    matrix = np.random.default_rng(5).random((200, 22))
    sequences = build_sequences(matrix, np.arange(200) / 30.0, config)
    expected = len(range(0, 200 - 16 + 1 - 32 + 1, 8))
    assert sequences.shape[0] == expected


# ---------------------------------------------------------------------------
# Tabular stage
# ---------------------------------------------------------------------------
def test_akima_length_and_signed_channels():
    frame = make_frame_table(30)
    config = PreprocessConfig()
    out = interpolate_akima(frame[["AU01", "valence", "arousal"]], config)
    assert len(out) == 4 * (30 - 1) + 1
    assert (out["valence"] < 1).all()
    assert (out["AU01"] >= 0).all()


def test_csv_to_sequences_shape(tmp_path):
    path = tmp_path / "clip.csv"
    make_frame_table(80).to_csv(path, index=False)
    sequences = csv_to_sequences(path, PreprocessConfig(interp=1))
    assert sequences.shape[1:] == (32, 353)


def test_build_dataset_with_labels(tmp_path):
    rows = []
    for index, label in enumerate(["happiness", "sadness", "surprise"]):
        path = tmp_path / f"clip_{index}.csv"
        make_frame_table(80, seed=index).to_csv(path, index=False)
        rows.append({"file": path.name, "label": label, "subject": f"S{index}"})
    pd.DataFrame(rows).to_csv(tmp_path / "labels.csv", index=False)

    sequences, labels, subjects, files = build_dataset(
        tmp_path, PreprocessConfig(interp=1), labels_csv=tmp_path / "labels.csv"
    )
    assert sequences.shape[2] == 353
    assert set(labels) == {"happiness", "sadness", "surprise"}
    assert len(set(files)) == 3
    assert set(subjects) == {"S0", "S1", "S2"}


def test_mirror_variants_are_collapsed_and_match_labels(tmp_path):
    from core import build_dataset

    for variant in (1, 2):
        path = tmp_path / f"S001-100_pyfeat-{variant}.csv"
        make_frame_table(80, seed=variant).to_csv(path, index=False)
    pd.DataFrame(
        {"csv_filename": ["S001-100"], "emotion_name": ["happiness"]}
    ).to_csv(tmp_path / "labels.csv", index=False)

    sequences, labels, _, files = build_dataset(
        tmp_path, PreprocessConfig(interp=1), labels_csv=tmp_path / "labels.csv"
    )
    assert set(labels) == {"happiness"}
    assert set(files) == {"S001-100_pyfeat-2.csv"}
    assert len(sequences) > 0


def test_legacy_metadata_columns_are_accepted(tmp_path):
    from core import load_label_file

    path = tmp_path / "legacy.csv"
    pd.DataFrame(
        {"csv_filename": ["S001-001.csv"], "emotion_name": ["happiness"], "subject": ["S001"]}
    ).to_csv(path, index=False)
    labels, groups = load_label_file(path)
    assert labels == {"s001001": "happiness"}
    assert groups == {"s001001": "S001"}


# ---------------------------------------------------------------------------
# Models, metrics and checkpoints
# ---------------------------------------------------------------------------
def test_gru_forward_on_cpu():
    model = build_model(353, 3, ModelConfig(backbone="gru"))
    model.eval()
    with torch.no_grad():
        logits = model(torch.randn(4, 32, 353))
    assert logits.shape == (4, 3)


def test_lstm_attention_forward_on_cpu():
    model = build_model(353, 3, ModelConfig(backbone="lstm_attn"))
    model.eval()
    with torch.no_grad():
        logits = model(torch.randn(4, 32, 353))
    assert logits.shape == (4, 3)
    assert 300_000 < sum(p.numel() for p in model.parameters()) < 500_000


def test_gru_attention_forward_on_cpu():
    model = build_model(353, 3, ModelConfig(backbone="gru_attn"))
    model.eval()
    with torch.no_grad():
        logits = model(torch.randn(4, 32, 353))
    assert logits.shape == (4, 3)


def test_gru_mhap_forward_on_cpu():
    model = build_model(353, 3, ModelConfig(backbone="gru_mhap"))
    model.eval()
    with torch.no_grad():
        logits = model(torch.randn(4, 32, 353))
    assert logits.shape == (4, 3)
    assert 150_000 < sum(p.numel() for p in model.parameters()) < 200_000


def test_dataset_augmentation_preserves_timestamp_channel():
    sequences = np.ones((4, 32, 353), dtype=np.float32)
    labels = np.zeros(4, dtype=int)
    dataset = SequenceDataset(sequences, labels, augment=True, seed=7)
    for index in range(len(dataset)):
        features, _ = dataset[index]
        np.testing.assert_allclose(features[:, 0].numpy(), 1.0)


def test_metrics():
    metrics = compute_metrics([0, 0, 1, 2], [0, 1, 1, 2])
    assert metrics["accuracy"] == pytest.approx(0.75)
    assert metrics["uar"] == pytest.approx((0.5 + 1.0 + 1.0) / 3)
    assert metrics["n"] == 4


def test_demo_summary_format():
    from demo_predic import format_summary

    classes = ["Anger", "Disgust", "Fear", "Happiness", "Sadness", "Surprise"]
    probabilities = np.array([0.048, 0.045, 0.219, 0.031, 0.042, 0.615])
    text = format_summary("clip.csv", 36, classes, probabilities)
    lines = text.splitlines()
    assert lines[0] == "clip.csv | 36 sequences | Surprise (0.615)"
    assert "Surprise 0.615" not in lines[1]
    assert lines[1].startswith("  Anger 0.048")

    comma = format_summary("clip.csv", 36, classes, probabilities, decimal="comma")
    assert comma.splitlines()[0] == "clip.csv | 36 sequences | Surprise (0,615)"


def test_checkpoint_roundtrip(tmp_path):
    model = build_model(353, 3, ModelConfig(backbone="gru"))
    metadata = {
        "classes": ["a", "b", "c"],
        "input_dim": 353,
        "preprocess": PreprocessConfig().__dict__,
        "model": ModelConfig(backbone="gru").__dict__,
    }
    path = save_checkpoint(tmp_path / "model.pth", model, metadata)
    state, loaded = load_checkpoint(path)
    assert loaded["classes"] == ["a", "b", "c"]
    assert state["proj_in.weight"].shape == (96, 353)
