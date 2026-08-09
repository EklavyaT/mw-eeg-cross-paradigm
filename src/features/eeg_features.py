"""EEG preprocessing and feature extraction utilities."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Tuple

import numpy as np
from scipy.signal import butter, filtfilt, iirnotch, welch


DEFAULT_BANDS: Dict[str, Tuple[float, float]] = {
    "delta": (1.0, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
    "gamma": (30.0, 40.0),
}

DEFAULT_REGIONS: Dict[str, List[str]] = {
    "frontal": [
        "FP1",
        "FP2",
        "AF3",
        "AF4",
        "AF7",
        "AF8",
        "F1",
        "F2",
        "F3",
        "F4",
        "F5",
        "F6",
        "F7",
        "F8",
        "FZ",
    ],
    "central": [
        "FC1",
        "FC2",
        "FC3",
        "FC4",
        "FC5",
        "FC6",
        "FCZ",
        "C1",
        "C2",
        "C3",
        "C4",
        "C5",
        "C6",
        "CZ",
    ],
    "temporal": ["FT7", "FT8", "T7", "T8", "TP7", "TP8"],
    "parietal": [
        "CP1",
        "CP2",
        "CP3",
        "CP4",
        "CP5",
        "CP6",
        "CPZ",
        "P1",
        "P2",
        "P3",
        "P4",
        "P5",
        "P6",
        "P7",
        "P8",
        "PZ",
    ],
    "occipital": ["O1", "O2", "OZ", "PO3", "PO4", "PO7", "PO8", "POZ"],
}


@dataclass
class FilterConfig:
    """Configuration for optional EEG filtering."""

    bandpass: Tuple[float, float] | None = (1.0, 40.0)
    notch: float | None = None


@dataclass
class EEGFeatureConfig:
    """Configuration for engineered EEG features."""

    bands: Dict[str, Tuple[float, float]] = None
    include_relative: bool = True
    include_ratios: bool = True
    include_theta_beta: bool = True
    include_spectral_entropy: bool = True
    include_hjorth: bool = True
    include_time_stats: bool = False
    region_agg: bool = False
    regions: Dict[str, List[str]] | None = None

    def __post_init__(self) -> None:
        if self.bands is None:
            self.bands = DEFAULT_BANDS
        if self.regions is None:
            self.regions = DEFAULT_REGIONS


EPS = 1e-8


def apply_bandpass(data: np.ndarray, sfreq: float, band: Tuple[float, float]) -> np.ndarray:
    """Apply a Butterworth bandpass filter.

    Args:
        data: Array of shape (samples, channels).
        sfreq: Sampling frequency in Hz.
        band: (low, high) cutoff frequencies.
    """
    low, high = band
    nyq = 0.5 * sfreq
    b, a = butter(N=4, Wn=[low / nyq, high / nyq], btype="band")
    return filtfilt(b, a, data, axis=0)


def apply_notch(data: np.ndarray, sfreq: float, notch_freq: float) -> np.ndarray:
    """Apply a notch filter to remove line noise."""
    nyq = 0.5 * sfreq
    q = 30.0
    b, a = iirnotch(w0=notch_freq / nyq, Q=q)
    return filtfilt(b, a, data, axis=0)


def preprocess_eeg(
    data: np.ndarray,
    sfreq: float,
    bandpass: Tuple[float, float] | None = (1.0, 40.0),
    notch: float | None = None,
) -> np.ndarray:
    """Apply optional notch and bandpass filtering."""
    if notch:
        data = apply_notch(data, sfreq, notch)
    if bandpass:
        data = apply_bandpass(data, sfreq, bandpass)
    return data


def _sanitize_name(name: str) -> str:
    return name.strip().replace(" ", "_").replace("-", "_").upper()


def _clean_signals(signals: np.ndarray) -> np.ndarray:
    """Replace NaNs with per-signal mean for stable feature extraction."""
    signals = np.asarray(signals, dtype=float)
    if signals.ndim == 1:
        signals = signals[None, :]
    cleaned = signals.copy()
    for idx in range(cleaned.shape[0]):
        sig = cleaned[idx]
        if np.all(np.isnan(sig)):
            cleaned[idx] = 0.0
            continue
        mean_val = np.nanmean(sig)
        cleaned[idx] = np.where(np.isnan(sig), mean_val, sig)
    return cleaned


def _compute_psd(signals: np.ndarray, sfreq: float, nperseg: int | None = None) -> Tuple[np.ndarray, np.ndarray]:
    if nperseg is None:
        nperseg = min(256, signals.shape[1])
    freqs, psd = welch(signals, fs=sfreq, nperseg=nperseg, axis=1)
    return freqs, psd


def _bandpower_from_psd(
    freqs: np.ndarray,
    psd: np.ndarray,
    band: Tuple[float, float],
) -> np.ndarray:
    low, high = band
    idx = np.logical_and(freqs >= low, freqs <= high)
    if not idx.any():
        return np.zeros(psd.shape[0], dtype=float)
    return np.trapz(psd[:, idx], freqs[idx], axis=1)


def _spectral_entropy(freqs: np.ndarray, psd: np.ndarray, band: Tuple[float, float]) -> np.ndarray:
    low, high = band
    idx = np.logical_and(freqs >= low, freqs <= high)
    psd_band = psd[:, idx]
    psd_sum = psd_band.sum(axis=1, keepdims=True) + EPS
    psd_norm = psd_band / psd_sum
    entropy = -np.sum(psd_norm * np.log(psd_norm + EPS), axis=1)
    norm = np.log(psd_norm.shape[1])
    return entropy / norm


def _hjorth_params(signal: np.ndarray) -> Tuple[float, float, float]:
    x = signal
    var_x = np.var(x)
    if var_x < 1e-10:
        return 0.0, 0.0, 0.0
    dx = np.diff(x)
    ddx = np.diff(dx)
    var_dx = np.var(dx)
    var_ddx = np.var(ddx)
    activity = var_x
    mobility = np.sqrt((var_dx + EPS) / (var_x + EPS))
    complexity = np.sqrt((var_ddx + EPS) / (var_dx + EPS)) / (mobility + EPS)
    return float(activity), float(mobility), float(complexity)


def _time_stats(signal: np.ndarray) -> Tuple[float, float]:
    rms = float(np.sqrt(np.mean(signal**2)))
    var = float(np.var(signal))
    return rms, var


def _aggregate_regions(
    eeg_window: np.ndarray,
    channel_names: List[str] | None,
    regions: Dict[str, List[str]],
) -> Tuple[np.ndarray, List[str]]:
    if not channel_names:
        return eeg_window, [f"CH{idx}" for idx in range(eeg_window.shape[0])]

    name_map = {idx: _sanitize_name(name) for idx, name in enumerate(channel_names)}
    regions_used = []
    region_signals = []

    for region_name, region_channels in regions.items():
        region_set = {_sanitize_name(ch) for ch in region_channels}
        indices = [idx for idx, name in name_map.items() if name in region_set]
        if not indices:
            continue
        region_signal = np.nanmean(eeg_window[indices, :], axis=0)
        region_signals.append(region_signal)
        regions_used.append(region_name)

    if not regions_used:
        return eeg_window, [_sanitize_name(name) for name in channel_names]

    return np.vstack(region_signals), regions_used


def extract_eeg_features(
    eeg_window: np.ndarray,
    sfreq: float,
    channel_names: List[str] | None = None,
    config: EEGFeatureConfig | None = None,
) -> Tuple[np.ndarray, List[str]]:
    """Extract engineered EEG features for one window.

    Args:
        eeg_window: Array of shape (channels, time).
        sfreq: Sampling frequency.
        channel_names: Optional channel names matching eeg_window order.
        config: Feature configuration.
    Returns:
        Tuple of (feature_vector, feature_names).
    """
    if config is None:
        config = EEGFeatureConfig()

    eeg_window = _clean_signals(eeg_window)
    if config.region_agg:
        signals, signal_names = _aggregate_regions(eeg_window, channel_names, config.regions)
    else:
        signals = eeg_window
        signal_names = [
            _sanitize_name(name) if channel_names else f"CH{idx}"
            for idx, name in enumerate(channel_names or range(eeg_window.shape[0]))
        ]

    freqs, psd = _compute_psd(signals, sfreq)
    total_band = (1.0, 40.0)
    total_power = _bandpower_from_psd(freqs, psd, total_band) + EPS

    feature_parts = []
    feature_names: List[str] = []

    band_powers = {}
    for band_name, band in config.bands.items():
        power = _bandpower_from_psd(freqs, psd, band)
        band_powers[band_name] = power
        feature_parts.append(power)
        feature_names.extend([f"{sig}__bp_{band_name}" for sig in signal_names])

    if config.include_relative:
        for band_name in config.bands.keys():
            rel = band_powers[band_name] / total_power
            feature_parts.append(rel)
            feature_names.extend([f"{sig}__rel_bp_{band_name}" for sig in signal_names])

    if config.include_ratios:
        theta = band_powers.get("theta")
        alpha = band_powers.get("alpha")
        beta = band_powers.get("beta")
        if theta is not None and alpha is not None:
            ratio = theta / (alpha + EPS)
            feature_parts.append(ratio)
            feature_names.extend([f"{sig}__ratio_theta_alpha" for sig in signal_names])
        if beta is not None and alpha is not None:
            ratio = beta / (alpha + EPS)
            feature_parts.append(ratio)
            feature_names.extend([f"{sig}__ratio_beta_alpha" for sig in signal_names])
        if config.include_theta_beta and theta is not None and beta is not None:
            ratio = theta / (beta + EPS)
            feature_parts.append(ratio)
            feature_names.extend([f"{sig}__ratio_theta_beta" for sig in signal_names])

    if config.include_spectral_entropy:
        entropy = _spectral_entropy(freqs, psd, total_band)
        feature_parts.append(entropy)
        feature_names.extend([f"{sig}__spectral_entropy" for sig in signal_names])

    if config.include_hjorth:
        activities = []
        mobilities = []
        complexities = []
        for idx in range(signals.shape[0]):
            activity, mobility, complexity = _hjorth_params(signals[idx])
            activities.append(activity)
            mobilities.append(mobility)
            complexities.append(complexity)
        feature_parts.append(np.array(activities))
        feature_names.extend([f"{sig}__hjorth_activity" for sig in signal_names])
        feature_parts.append(np.array(mobilities))
        feature_names.extend([f"{sig}__hjorth_mobility" for sig in signal_names])
        feature_parts.append(np.array(complexities))
        feature_names.extend([f"{sig}__hjorth_complexity" for sig in signal_names])

    if config.include_time_stats:
        rms_vals = []
        var_vals = []
        for idx in range(signals.shape[0]):
            rms, var = _time_stats(signals[idx])
            rms_vals.append(rms)
            var_vals.append(var)
        feature_parts.append(np.array(rms_vals))
        feature_names.extend([f"{sig}__time_rms" for sig in signal_names])
        feature_parts.append(np.array(var_vals))
        feature_names.extend([f"{sig}__time_var" for sig in signal_names])

    features = np.concatenate(feature_parts, axis=0)
    nan_count = int(np.isnan(features).sum()) + int(np.isinf(features).sum())
    if nan_count > 0:
        import warnings
        warnings.warn(f"EEG feature extraction: replaced {nan_count}/{features.size} NaN/Inf values with 0")
    features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
    return features.astype(float), feature_names


def compute_eeg_features(
    eeg_windows: np.ndarray,
    sfreq: float,
    channel_names: List[str] | None = None,
    config: EEGFeatureConfig | None = None,
) -> Tuple[np.ndarray, List[str]]:
    """Compute features for multiple windows.

    Returns:
        Tuple of (features_matrix, feature_names).
    """
    if config is None:
        config = EEGFeatureConfig()

    features = []
    feature_names: List[str] = []
    for idx, window in enumerate(eeg_windows):
        feats, names = extract_eeg_features(window, sfreq, channel_names, config)
        if not feature_names:
            feature_names = names
        features.append(feats)
    return np.asarray(features), feature_names
