"""Riemannian geometry feature extraction for EEG covariance matrices."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
from pyriemann.estimation import Covariances
from pyriemann.tangentspace import TangentSpace
from scipy.signal import butter, filtfilt


# Standard 10-20 system: 19 channels used by default to keep memory
# manageable on free Google Colab (~12 GB RAM).
STANDARD_10_20: List[str] = [
    "FP1", "FP2", "F3", "F4", "C3", "C4", "P3", "P4",
    "O1", "O2", "F7", "F8", "T7", "T8", "P7", "P8",
    "FZ", "CZ", "PZ",
]

# Frequency bands for sub-band covariance matrices.
# Gamma is excluded because the data is already bandpass-filtered to 1-40 Hz.
RIEMANNIAN_BANDS: Dict[str, Tuple[float, float]] = {
    "delta": (1.0, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
}


def _sanitize_name(name: str) -> str:
    """Uppercase and strip a channel name for case-insensitive matching."""
    return name.strip().replace(" ", "_").replace("-", "_").upper()


def select_channels(
    eeg_windows: np.ndarray,
    eeg_channels: List[str],
    subset: List[str] = STANDARD_10_20,
) -> Tuple[np.ndarray, List[str]]:
    """Select a subset of EEG channels from windowed data.

    Args:
        eeg_windows: Shape (N, n_channels, n_time).
        eeg_channels: Channel names matching axis 1.
        subset: Desired channel names.

    Returns:
        (filtered_windows, selected_channel_names) where
        filtered_windows has shape (N, len(subset), n_time).
    """
    name_to_idx = {_sanitize_name(ch): i for i, ch in enumerate(eeg_channels)}
    indices = []
    selected_names = []
    for ch in subset:
        key = _sanitize_name(ch)
        if key not in name_to_idx:
            raise ValueError(
                f"Channel '{ch}' not found. Available: "
                f"{sorted(name_to_idx.keys())[:10]}..."
            )
        indices.append(name_to_idx[key])
        selected_names.append(ch)
    return eeg_windows[:, indices, :], selected_names


def _bandpass_batch(
    data: np.ndarray,
    sfreq: float,
    band: Tuple[float, float],
) -> np.ndarray:
    """Bandpass filter a batch of EEG windows.

    Args:
        data: Shape (N, n_channels, n_time), float64.
        sfreq: Sampling frequency in Hz.
        band: (low, high) cutoff in Hz.

    Returns:
        Filtered array, same shape.
    """
    low, high = band
    nyq = 0.5 * sfreq
    b, a = butter(N=4, Wn=[low / nyq, high / nyq], btype="band")
    # axis=-1 filters along the time dimension for every window and channel
    return filtfilt(b, a, data, axis=-1)


def compute_band_covariances(
    eeg_windows: np.ndarray,
    sfreq: float,
    bands: Optional[Dict[str, Tuple[float, float]]] = None,
    batch_size: int = 1000,
) -> np.ndarray:
    """Compute Ledoit-Wolf covariance matrices per frequency band.

    Args:
        eeg_windows: Shape (N, n_channels, n_time), any float dtype.
        sfreq: Sampling frequency in Hz.
        bands: Frequency bands. Defaults to RIEMANNIAN_BANDS.
        batch_size: Process this many windows at a time to limit memory.

    Returns:
        Covariance matrices, shape (N, n_bands, n_ch, n_ch), float64.
    """
    if bands is None:
        bands = RIEMANNIAN_BANDS

    band_list = list(bands.items())
    n_windows, n_ch, n_time = eeg_windows.shape
    n_bands = len(band_list)

    covs = np.empty((n_windows, n_bands, n_ch, n_ch), dtype=np.float64)
    cov_est = Covariances(estimator="lwf")

    for b_idx, (band_name, band_range) in enumerate(band_list):
        print(f"  Computing covariances for {band_name} band "
              f"({band_range[0]}-{band_range[1]} Hz)...")
        for start in range(0, n_windows, batch_size):
            end = min(start + batch_size, n_windows)
            batch = eeg_windows[start:end].astype(np.float64)
            filtered = _bandpass_batch(batch, sfreq, band_range)
            # pyriemann expects (n_trials, n_channels, n_samples)
            covs[start:end, b_idx] = cov_est.fit_transform(filtered)

    return covs


def compute_tangent_features_fold(
    covs_train: np.ndarray,
    covs_test: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Project covariance matrices to tangent space, per band.

    The Riemannian mean is computed from training data only to prevent
    data leakage.

    Args:
        covs_train: Shape (N_train, n_bands, n_ch, n_ch).
        covs_test: Shape (N_test, n_bands, n_ch, n_ch).

    Returns:
        (train_features, test_features) where each has shape
        (N, n_bands * n_ch * (n_ch + 1) / 2).
    """
    n_bands = covs_train.shape[1]
    train_parts = []
    test_parts = []

    for b in range(n_bands):
        ts = TangentSpace()
        ts.fit(covs_train[:, b, :, :])
        train_parts.append(ts.transform(covs_train[:, b, :, :]))
        test_parts.append(ts.transform(covs_test[:, b, :, :]))

    train_features = np.hstack(train_parts)
    test_features = np.hstack(test_parts)
    return train_features, test_features
