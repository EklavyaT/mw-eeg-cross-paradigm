"""Dataset loader for Tang & Li 2023 mind-wandering EEG data.

The dataset contains pre-processed, band-filtered, 2-second EEG epochs
from 14 subjects performing focused learning (on-task) vs future planning
(mind-wandering) during video watching.

Data format: .mat files with variable 'fea' containing band-filtered
EEG segments. Each file = one subject x task x block.

Reference: Tang, Liang & Li (2023), Frontiers in Human Neuroscience.
Data: https://osf.io/7mj5e/
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import re

import numpy as np
from scipy.io import loadmat


# 8 channels in 10-20 system, referenced to Cz
TANG_LI_CHANNELS = ["F3", "F4", "T3", "C3", "C4", "T4", "O1", "O2"]

# Band indices in the .mat files
BAND_NAMES = ["delta", "theta", "alpha", "beta", "broadband"]
BAND_INDICES = {"delta": 0, "theta": 1, "alpha": 2, "beta": 3, "broadband": 4}

# Use only the 4 sub-bands for Riemannian (matching their pipeline)
RIEMANNIAN_BAND_INDICES = [0, 1, 2, 3]  # delta, theta, alpha, beta


@dataclass
class TangLiData:
    """Container for Tang & Li dataset."""
    # Band-filtered epochs: shape (N, n_bands, n_channels, n_time)
    band_epochs: np.ndarray
    labels: np.ndarray          # 0=on-task, 1=mind-wandering
    subject_ids: np.ndarray     # subject string IDs
    task_ids: np.ndarray        # "1" (focused) or "2" (planning)
    block_ids: np.ndarray       # "1" or "2"
    channels: List[str]
    sample_rate: int


def _parse_filename(fname: str) -> Tuple[str, str, str]:
    """Extract subject, task, block from filename like sub01_1_2.set_fea.mat."""
    match = re.match(r"sub(\d+)_(\d+)_(\d+)", fname)
    if not match:
        raise ValueError(f"Cannot parse filename: {fname}")
    return match.group(1), match.group(2), match.group(3)


def load_tang_li(
    data_dir: str,
    bands: Optional[List[int]] = None,
    max_subjects: Optional[int] = None,
) -> TangLiData:
    """Load Tang & Li 2023 band-filtered EEG epochs.

    Args:
        data_dir: Path to folder containing .mat files (or parent
                  containing epo_duration=2_fir/).
        bands: Which band indices to load. Default: [0,1,2,3] (delta-beta).
        max_subjects: Limit number of subjects (for quick testing).

    Returns:
        TangLiData with band_epochs shape (N, n_bands, 8, 512).
    """
    if bands is None:
        bands = RIEMANNIAN_BAND_INDICES

    root = Path(data_dir)

    # Check if .mat files are directly in root or in a subfolder
    mat_files = sorted(root.glob("*.mat"))
    if not mat_files:
        # Try subfolder
        sub = root / "epo_duration=2_fir"
        if sub.exists():
            mat_files = sorted(sub.glob("*.mat"))
    if not mat_files:
        # Try one more level
        for child in root.iterdir():
            if child.is_dir():
                mat_files = sorted(child.glob("*.mat"))
                if mat_files:
                    break

    if not mat_files:
        raise FileNotFoundError(
            f"No .mat files found in {data_dir} or its subdirectories."
        )

    # Group by subject
    subject_files: Dict[str, List[Path]] = {}
    for f in mat_files:
        try:
            subj, task, block = _parse_filename(f.stem)
            subject_files.setdefault(subj, []).append(f)
        except ValueError:
            continue

    subjects = sorted(subject_files.keys())
    if max_subjects:
        subjects = subjects[:max_subjects]

    all_epochs = []
    all_labels = []
    all_subjects = []
    all_tasks = []
    all_blocks = []

    for subj in subjects:
        for fpath in sorted(subject_files[subj]):
            subj_id, task_id, block_id = _parse_filename(fpath.stem)

            # Label: task 1 = focused (0), task 2 = planning/MW (1)
            label = 0 if task_id == "1" else 1

            try:
                mat = loadmat(str(fpath))
                fea = mat["fea"]
            except Exception as e:
                print(f"  Warning: skipping {fpath.name} ({e})")
                continue

            # Extract requested bands
            band_data = []
            for b_idx in bands:
                try:
                    # fea[0][0][band_id] -> (channels, timepoints, n_epochs)
                    arr = fea[0][0][b_idx]
                    if arr.ndim == 3:
                        # Transpose to (n_epochs, channels, timepoints)
                        arr = arr.transpose(2, 0, 1)
                    band_data.append(arr)
                except (IndexError, Exception) as e:
                    print(f"  Warning: band {b_idx} missing in {fpath.name}: {e}")
                    band_data = None
                    break

            if band_data is None:
                continue

            n_epochs = band_data[0].shape[0]

            # Stack bands: (n_epochs, n_bands, channels, timepoints)
            stacked = np.stack(band_data, axis=1).astype(np.float64)

            all_epochs.append(stacked)
            all_labels.extend([label] * n_epochs)
            all_subjects.extend([f"sub{subj_id}"] * n_epochs)
            all_tasks.extend([task_id] * n_epochs)
            all_blocks.extend([block_id] * n_epochs)

    if not all_epochs:
        raise RuntimeError("No epochs loaded. Check data directory and file format.")

    band_epochs = np.concatenate(all_epochs, axis=0)

    print(f"Loaded {band_epochs.shape[0]} epochs from {len(subjects)} subjects")
    print(f"Shape: {band_epochs.shape} (epochs x bands x channels x time)")
    print(f"Labels: {sum(1 for l in all_labels if l == 0)} on-task, "
          f"{sum(1 for l in all_labels if l == 1)} MW")

    return TangLiData(
        band_epochs=band_epochs,
        labels=np.array(all_labels),
        subject_ids=np.array(all_subjects),
        task_ids=np.array(all_tasks),
        block_ids=np.array(all_blocks),
        channels=TANG_LI_CHANNELS,
        sample_rate=256,
    )
