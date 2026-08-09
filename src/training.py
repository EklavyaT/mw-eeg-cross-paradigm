"""Training and evaluation helpers for classical ML pipelines."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Tuple

import numpy as np
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import f1_score


def split_train_val_groups(
    indices: np.ndarray,
    groups: np.ndarray,
    val_frac: float,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Group-aware train/val split."""
    gss = GroupShuffleSplit(n_splits=1, test_size=val_frac, random_state=seed)
    train_idx, val_idx = next(gss.split(indices, groups=groups))
    return indices[train_idx], indices[val_idx]


def assert_no_group_overlap(train_groups: np.ndarray, test_groups: np.ndarray) -> None:
    """Ensure no group leakage between splits."""
    overlap = set(train_groups).intersection(set(test_groups))
    if overlap:
        raise ValueError(f"Group leakage detected: {sorted(overlap)[:5]}")


def aggregate_predictions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    group_ids: np.ndarray,
    agg: str = "mean",
) -> Tuple[np.ndarray, np.ndarray]:
    """Aggregate window predictions by group (subject/run)."""
    groups = {}
    for idx, gid in enumerate(group_ids):
        groups.setdefault(gid, []).append(idx)

    agg_true = []
    agg_prob = []
    for gid, indices in groups.items():
        labels = y_true[indices]
        probs = y_prob[indices]
        if agg == "median":
            prob_val = float(np.nanmedian(probs))
        else:
            prob_val = float(np.nanmean(probs))
        label_val = int(np.nanmean(labels) >= 0.5)
        agg_true.append(label_val)
        agg_prob.append(prob_val)

    return np.asarray(agg_true), np.asarray(agg_prob)


def tune_gate_threshold(
    eye_quality: np.ndarray,
    default_threshold: float = 0.5,
) -> float:
    """Compute gate threshold from training data eye quality distribution.

    Uses the median of training eye_quality so the threshold generalises
    to unseen subjects without leaking test information.
    """
    valid = eye_quality[~np.isnan(eye_quality)]
    if valid.size == 0:
        return float(default_threshold)
    return float(np.median(valid))
