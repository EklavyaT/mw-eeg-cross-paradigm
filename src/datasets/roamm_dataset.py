"""Dataset loader and windowing for ROAMM."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple
import re

import numpy as np
import pandas as pd

from src.features.eeg_features import preprocess_eeg


KNOWN_EEG_CHANNELS = [
    "FP1",
    "FP2",
    "AF3",
    "AF4",
    "F7",
    "F5",
    "F3",
    "F1",
    "FZ",
    "F2",
    "F4",
    "F6",
    "F8",
    "FT7",
    "FC5",
    "FC3",
    "FC1",
    "FCZ",
    "FC2",
    "FC4",
    "FC6",
    "FT8",
    "T7",
    "C5",
    "C3",
    "C1",
    "CZ",
    "C2",
    "C4",
    "C6",
    "T8",
    "TP7",
    "CP5",
    "CP3",
    "CP1",
    "CPZ",
    "CP2",
    "CP4",
    "CP6",
    "TP8",
    "P7",
    "P5",
    "P3",
    "P1",
    "PZ",
    "P2",
    "P4",
    "P6",
    "P8",
    "PO7",
    "PO3",
    "POZ",
    "PO4",
    "PO8",
    "O1",
    "OZ",
    "O2",
]

EYE_FEATURE_NAMES = [
    "fixation_rate",
    "saccade_rate",
    "blink_rate",
    "pupil_mean",
    "pupil_std",
    "pupil_missing_frac",
    "gaze_vel_mean",
    "gaze_vel_std",
    "gaze_missing_frac",
]


@dataclass
class RoammConfig:
    """Configuration for ROAMM loading and preprocessing."""

    data_dir: str = "data/roamm"
    sample_rate: int = 256
    window_sec: float = 2.0
    stride_sec: float = 0.5
    label_col: str = "is_mw"
    reading_col: str = "first_pass_reading"
    label_threshold: float = 0.5
    subject_col: str = "subject_id"
    run_col: str = "run_id"
    eeg_channels: Optional[List[str]] = None
    zscore_eeg: bool = True
    zscore_eye: bool = True
    bandpass: Optional[Tuple[float, float]] = (1.0, 40.0)
    notch: Optional[float] = None
    max_nan_frac: float = 0.1
    min_samples: int = 600
    max_files: Optional[int] = None
    max_windows: Optional[int] = None
    max_windows_per_file: Optional[int] = None
    eeg_storage_dtype: str = "float16"


@dataclass
class RoammWindowedData:
    """Windowed ROAMM data and metadata."""

    eeg_windows: np.ndarray
    labels: np.ndarray
    label_fractions: np.ndarray
    eye_features: np.ndarray
    eye_quality: np.ndarray
    subject_ids: np.ndarray
    run_ids: np.ndarray
    eeg_channels: List[str]
    eye_feature_names: List[str]
    sample_rate: int


def _find_pkl_files(data_dir: str) -> List[Path]:
    root = Path(data_dir)
    if not root.exists():
        return []
    return sorted(root.rglob("*.pkl"))


def _normalize_col(col: str) -> str:
    return col.replace("EEG_", "").replace("eeg_", "").replace("EEG", "").upper()


def _infer_subject_id(path: Path, df: pd.DataFrame, subject_col: str) -> str:
    if subject_col in df.columns:
        return str(df[subject_col].iloc[0])
    for part in path.parts:
        match = re.match(r"^sub-?([0-9A-Za-z]+)$", part, flags=re.IGNORECASE)
        if match:
            return match.group(1)
        match = re.match(r"^(s\d+)$", part, flags=re.IGNORECASE)
        if match:
            return match.group(1)
    match = re.search(r"(s\d+)", path.stem, flags=re.IGNORECASE)
    if match:
        return match.group(1)
    return path.stem


def _infer_run_id(path: Path, df: pd.DataFrame, run_col: str) -> str:
    if run_col in df.columns:
        return str(df[run_col].iloc[0])
    for part in path.parts:
        match = re.search(r"run-?(\d+)", part, flags=re.IGNORECASE)
        if match:
            return match.group(1)
    match = re.search(r"run-?(\d+)", path.stem, flags=re.IGNORECASE)
    if match:
        return match.group(1)
    return "0"


def _detect_eeg_columns(df: pd.DataFrame, eeg_channels: Optional[List[str]]) -> List[str]:
    cols = list(df.columns)
    if eeg_channels:
        missing = [c for c in eeg_channels if c not in cols]
        if missing:
            raise ValueError(f"Missing EEG channels: {missing}")
        return eeg_channels

    known_set = {c.upper() for c in KNOWN_EEG_CHANNELS}
    eeg_cols = []
    for col in cols:
        norm = _normalize_col(col)
        if norm in known_set:
            eeg_cols.append(col)

    if eeg_cols:
        return eeg_cols

    eeg_cols = [c for c in cols if c.lower().startswith("eeg")]
    if eeg_cols:
        return eeg_cols

    exclude_keywords = ["pupil", "gaze", "fix", "saccade", "blink", "is_mw", "first_pass"]
    numeric_cols = [c for c in cols if np.issubdtype(df[c].dtype, np.number)]
    eeg_cols = [c for c in numeric_cols if not any(k in c.lower() for k in exclude_keywords)]
    if not eeg_cols:
        raise ValueError("Could not infer EEG channels; provide eeg_channels in config.")
    return eeg_cols


def _find_first_column(df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
    lower_map = {c.lower(): c for c in df.columns}
    for name in candidates:
        if name.lower() in lower_map:
            return lower_map[name.lower()]
    for col in df.columns:
        for name in candidates:
            if name.lower() in col.lower():
                return col
    return None


def _detect_eye_columns(df: pd.DataFrame) -> Dict[str, Optional[str]]:
    return {
        "gaze_x": _find_first_column(df, ["gaze_x", "gazex", "x_gaze", "gaze_x_averaged"]),
        "gaze_y": _find_first_column(df, ["gaze_y", "gazey", "y_gaze", "gaze_y_averaged"]),
        "pupil": _find_first_column(df, ["pupil", "pupil_size", "pupil_diameter", "pupil_mean"]),
        "is_fixation": _find_first_column(df, ["is_fixation", "fixation", "fixation_flag"]),
        "is_saccade": _find_first_column(df, ["is_saccade", "saccade", "saccade_flag"]),
        "is_blink": _find_first_column(df, ["is_blink", "blink", "blink_flag"]),
    }


def _safe_nanmean(arr: np.ndarray) -> float:
    arr = np.asarray(arr, dtype=float)
    if arr.size == 0 or np.all(np.isnan(arr)):
        return float("nan")
    return float(np.nanmean(arr))


def _safe_nanstd(arr: np.ndarray) -> float:
    arr = np.asarray(arr, dtype=float)
    if arr.size == 0 or np.all(np.isnan(arr)):
        return float("nan")
    return float(np.nanstd(arr))


def _zscore_vector(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr, dtype=float)
    valid = ~np.isnan(arr)
    if not valid.any():
        return arr
    mean = float(arr[valid].mean())
    std = float(arr[valid].std())
    if std == 0:
        std = 1.0
    return (arr - mean) / std


def _zscore_matrix(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr, dtype=float)
    valid = ~np.isnan(arr)
    count = valid.sum(axis=0)
    sum_vals = np.where(valid, arr, 0.0).sum(axis=0)
    mean = np.where(count > 0, sum_vals / count, 0.0)
    diff = np.where(valid, arr - mean, 0.0)
    var = np.where(count > 0, (diff**2).sum(axis=0) / count, 0.0)
    std = np.sqrt(var)
    std = np.where((std == 0) | (count == 0), 1.0, std)
    return (arr - mean) / std


def _fill_nan_per_channel(data: np.ndarray) -> Optional[np.ndarray]:
    """Fill NaNs per channel with channel mean.

    Args:
        data: Array of shape (channels, time).
    Returns:
        Filled array or None if a channel is entirely NaN.
    """
    filled = data.copy()
    for ch in range(filled.shape[0]):
        ch_data = filled[ch]
        if np.all(np.isnan(ch_data)):
            return None
        mean_val = np.nanmean(ch_data)
        filled[ch] = np.where(np.isnan(ch_data), mean_val, ch_data)
    return filled


def _compute_eye_features(
    window_df: pd.DataFrame,
    eye_cols: Dict[str, Optional[str]],
    sfreq: int,
) -> Tuple[np.ndarray, float]:
    """Compute eye-tracking features and quality score for one window."""
    fixation_rate = np.nan
    saccade_rate = np.nan
    blink_rate = np.nan

    if eye_cols.get("is_fixation"):
        fixation = window_df[eye_cols["is_fixation"]].to_numpy(dtype=float)
        fixation_rate = _safe_nanmean(fixation)

    if eye_cols.get("is_saccade"):
        saccade = window_df[eye_cols["is_saccade"]].to_numpy(dtype=float)
        saccade_rate = _safe_nanmean(saccade)

    if eye_cols.get("is_blink"):
        blink = window_df[eye_cols["is_blink"]].to_numpy(dtype=float)
        blink_rate = _safe_nanmean(blink)

    pupil_mean = np.nan
    pupil_std = np.nan
    pupil_missing_frac = np.nan
    if eye_cols.get("pupil"):
        pupil = window_df[eye_cols["pupil"]].to_numpy(dtype=float)
        pupil_mean = _safe_nanmean(pupil)
        pupil_std = _safe_nanstd(pupil)
        pupil_missing_frac = float(np.mean(np.isnan(pupil))) if pupil.size else 1.0

    gaze_vel_mean = np.nan
    gaze_vel_std = np.nan
    gaze_missing_frac = np.nan
    valid_gaze = np.nan
    if eye_cols.get("gaze_x") and eye_cols.get("gaze_y"):
        gaze_x = window_df[eye_cols["gaze_x"]].to_numpy(dtype=float)
        gaze_y = window_df[eye_cols["gaze_y"]].to_numpy(dtype=float)
        valid = np.logical_and(~np.isnan(gaze_x), ~np.isnan(gaze_y))
        if valid.any():
            dx = np.diff(gaze_x, prepend=gaze_x[0])
            dy = np.diff(gaze_y, prepend=gaze_y[0])
            speed = np.sqrt(dx**2 + dy**2) * sfreq
            speed[~valid] = np.nan
            gaze_vel_mean = _safe_nanmean(speed)
            gaze_vel_std = _safe_nanstd(speed)
            gaze_missing_frac = float(np.mean(~valid))
            valid_gaze = float(np.mean(valid))
        else:
            gaze_missing_frac = 1.0
            valid_gaze = 0.0

    feature_values = np.array(
        [
            fixation_rate,
            saccade_rate,
            blink_rate,
            pupil_mean,
            pupil_std,
            pupil_missing_frac,
            gaze_vel_mean,
            gaze_vel_std,
            gaze_missing_frac,
        ],
        dtype=float,
    )

    # Quality measures data completeness only (not behavioral features like
    # fixation_rate, which would confound the gated fusion model).
    quality_parts = []
    if not np.isnan(valid_gaze):
        quality_parts.append(valid_gaze)
    if not np.isnan(pupil_missing_frac):
        quality_parts.append(1.0 - pupil_missing_frac)
    quality = float(np.mean(quality_parts)) if quality_parts else 0.0

    return feature_values, quality


def _window_indices(n_samples: int, window_len: int, stride_len: int) -> Iterable[Tuple[int, int]]:
    start = 0
    while start + window_len <= n_samples:
        yield start, start + window_len
        start += stride_len


def load_roamm_windows(config: RoammConfig) -> RoammWindowedData:
    """Load ROAMM data and convert to sliding windows."""
    files = _find_pkl_files(config.data_dir)
    if not files:
        raise FileNotFoundError(
            f"No .pkl files found under {config.data_dir}. See data/download_roamm.md."
        )
    if config.max_files:
        files = files[: config.max_files]

    eeg_windows: List[np.ndarray] = []
    labels: List[int] = []
    label_fractions: List[float] = []
    eye_features: List[np.ndarray] = []
    eye_quality: List[float] = []
    subject_ids: List[str] = []
    run_ids: List[str] = []

    window_len = int(config.window_sec * config.sample_rate)
    stride_len = int(config.stride_sec * config.sample_rate)

    global_eeg_cols: Optional[List[str]] = None
    eeg_dtype = np.dtype(config.eeg_storage_dtype)

    for path in files:
        df = pd.read_pickle(path)
        if df.shape[0] < config.min_samples:
            continue

        if config.reading_col in df.columns:
            mask = df[config.reading_col].astype(float) == 1.0
            df = df[mask]
        if df.shape[0] < config.min_samples:
            continue

        subject_id = _infer_subject_id(path, df, config.subject_col)
        run_id = _infer_run_id(path, df, config.run_col)

        eeg_cols = _detect_eeg_columns(df, config.eeg_channels)
        if global_eeg_cols is None:
            global_eeg_cols = eeg_cols
        else:
            missing = [c for c in global_eeg_cols if c not in df.columns]
            if missing:
                raise ValueError(f"Missing EEG channels in {path.name}: {missing}")
            eeg_cols = global_eeg_cols

        eye_cols = _detect_eye_columns(df)
        eeg_data = df[eeg_cols].to_numpy(dtype=float)

        if config.bandpass or config.notch:
            eeg_data = preprocess_eeg(eeg_data, config.sample_rate, config.bandpass, config.notch)

        if config.zscore_eeg:
            eeg_data = _zscore_matrix(eeg_data)

        if config.zscore_eye and eye_cols.get("pupil"):
            df[eye_cols["pupil"]] = _zscore_vector(df[eye_cols["pupil"]].to_numpy(dtype=float))

        file_window_count = 0
        for start, end in _window_indices(len(df), window_len, stride_len):
            window_df = df.iloc[start:end]
            if config.label_col not in window_df.columns:
                raise ValueError(f"Label column {config.label_col} missing in {path.name}")

            label_vals = window_df[config.label_col].to_numpy(dtype=float)
            if label_vals.size == 0:
                continue
            nan_label_frac = float(np.mean(np.isnan(label_vals)))
            if nan_label_frac > 0.5:
                continue  # skip windows where >50% of labels are NaN
            label_vals = label_vals[~np.isnan(label_vals)]
            label_frac = float(np.mean(label_vals))
            label = int(label_frac >= config.label_threshold)

            eeg_window = eeg_data[start:end].T
            nan_frac = float(np.mean(np.isnan(eeg_window)))
            if nan_frac > config.max_nan_frac:
                continue

            filled = _fill_nan_per_channel(eeg_window)
            if filled is None:
                continue

            eye_vals, quality = _compute_eye_features(window_df, eye_cols, config.sample_rate)

            eeg_windows.append(filled.astype(eeg_dtype, copy=False))
            labels.append(label)
            label_fractions.append(label_frac)
            eye_features.append(eye_vals.astype(np.float32, copy=False))
            eye_quality.append(quality)
            subject_ids.append(subject_id)
            run_ids.append(run_id)
            file_window_count += 1

            if config.max_windows_per_file and file_window_count >= config.max_windows_per_file:
                break
            if config.max_windows and len(eeg_windows) >= config.max_windows:
                break

        if config.max_windows and len(eeg_windows) >= config.max_windows:
            break

    if not eeg_windows:
        raise RuntimeError("No windows were created. Check data and config settings.")

    return RoammWindowedData(
        eeg_windows=np.asarray(eeg_windows, dtype=eeg_dtype),
        labels=np.asarray(labels),
        label_fractions=np.asarray(label_fractions),
        eye_features=np.asarray(eye_features, dtype=np.float32),
        eye_quality=np.asarray(eye_quality, dtype=np.float32),
        subject_ids=np.asarray(subject_ids),
        run_ids=np.asarray(run_ids),
        eeg_channels=global_eeg_cols or [],
        eye_feature_names=EYE_FEATURE_NAMES,
        sample_rate=config.sample_rate,
    )
