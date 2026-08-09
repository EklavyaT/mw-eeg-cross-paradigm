"""EEG complexity feature extraction using nonlinear measures."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

from src.features.eeg_features import DEFAULT_REGIONS


def _sanitize_name(name: str) -> str:
    return name.strip().replace(" ", "_").replace("-", "_").upper()


def _region_average_signals(
    eeg_window: np.ndarray,
    eeg_channels: List[str],
    regions: Dict[str, List[str]],
) -> Tuple[np.ndarray, List[str]]:
    """Average EEG channels per brain region for one window.

    Args:
        eeg_window: Shape (n_channels, n_time).
        eeg_channels: Channel names.
        regions: Mapping from region name to channel lists.

    Returns:
        (region_signals, region_names) where region_signals has shape
        (n_regions, n_time).
    """
    name_to_idx = {_sanitize_name(ch): i for i, ch in enumerate(eeg_channels)}
    signals = []
    names = []

    for region_name, region_channels in regions.items():
        indices = [
            name_to_idx[_sanitize_name(ch)]
            for ch in region_channels
            if _sanitize_name(ch) in name_to_idx
        ]
        if not indices:
            continue
        region_signal = np.nanmean(eeg_window[indices, :], axis=0)
        signals.append(region_signal)
        names.append(region_name)

    return np.array(signals, dtype=np.float64), names


COMPLEXITY_MEASURES = [
    "sample_entropy",
    "perm_entropy",
    "lziv_complexity",
    "higuchi_fd",
    "dfa",
]


def _compute_single_window_complexity(
    region_signals: np.ndarray,
    region_names: List[str],
) -> Tuple[np.ndarray, List[str]]:
    """Compute 5 complexity measures for each brain region.

    Args:
        region_signals: Shape (n_regions, n_time).
        region_names: Region labels.

    Returns:
        (features, feature_names) where features has length
        n_regions * 5.
    """
    import antropy as ant

    features = []
    feature_names = []

    for r_idx, region in enumerate(region_names):
        sig = region_signals[r_idx].astype(np.float64)

        # Replace NaN with signal mean for stability
        if np.any(np.isnan(sig)):
            sig = np.where(np.isnan(sig), np.nanmean(sig), sig)

        try:
            se = float(ant.sample_entropy(sig, order=2))
        except Exception:
            se = float("nan")

        try:
            pe = float(ant.perm_entropy(sig, order=3, normalize=True))
        except Exception:
            pe = float("nan")

        try:
            binarized = (sig > np.median(sig)).astype(int)
            lz = float(ant.lziv_complexity(binarized, normalize=True))
        except Exception:
            lz = float("nan")

        try:
            hfd = float(ant.higuchi_fd(sig, kmax=10))
        except Exception:
            hfd = float("nan")

        try:
            dfa_val = float(ant.detrended_fluctuation(sig))
        except Exception:
            dfa_val = float("nan")

        features.extend([se, pe, lz, hfd, dfa_val])
        for measure in COMPLEXITY_MEASURES:
            feature_names.append(f"{region}__{measure}")

    return np.array(features, dtype=np.float64), feature_names


def compute_complexity_features(
    eeg_windows: np.ndarray,
    sfreq: float,
    eeg_channels: List[str],
    regions: Optional[Dict[str, List[str]]] = None,
) -> Tuple[np.ndarray, List[str]]:
    """Compute EEG complexity features for all windows.

    For each window, channels are averaged per brain region, then 5
    nonlinear measures are computed per region:
      - Sample Entropy
      - Permutation Entropy
      - Lempel-Ziv Complexity
      - Higuchi Fractal Dimension
      - Detrended Fluctuation Analysis (DFA)

    Args:
        eeg_windows: Shape (N, n_channels, n_time).
        sfreq: Sampling frequency (unused but kept for API consistency).
        eeg_channels: Channel names.
        regions: Brain region mapping. Defaults to DEFAULT_REGIONS (5 regions).

    Returns:
        (features_matrix, feature_names) where features_matrix has shape
        (N, n_regions * 5).
    """
    if regions is None:
        regions = DEFAULT_REGIONS

    try:
        from tqdm import tqdm
        iterator = tqdm(range(len(eeg_windows)), desc="Complexity features")
    except ImportError:
        iterator = range(len(eeg_windows))

    features_list = []
    feature_names = []

    for i in iterator:
        window = eeg_windows[i].astype(np.float64)
        region_signals, region_names = _region_average_signals(
            window, eeg_channels, regions
        )
        feats, names = _compute_single_window_complexity(region_signals, region_names)
        features_list.append(feats)
        if not feature_names:
            feature_names = names

    features_matrix = np.array(features_list, dtype=np.float64)

    # Replace NaN/Inf with 0
    nan_inf_count = int(np.isnan(features_matrix).sum() + np.isinf(features_matrix).sum())
    if nan_inf_count > 0:
        import warnings
        warnings.warn(
            f"Complexity features: replaced {nan_inf_count}/{features_matrix.size} "
            f"NaN/Inf values with 0"
        )
    features_matrix = np.nan_to_num(features_matrix, nan=0.0, posinf=0.0, neginf=0.0)

    return features_matrix, feature_names
