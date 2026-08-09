"""Inference for trained classical EEG/eye-tracking models."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

from src.features.eeg_features import EEGFeatureConfig, compute_eeg_features, preprocess_eeg
from src.models.baseline_logreg import load_model
from src.utils import load_json


def zscore_per_window(eeg_window: np.ndarray) -> np.ndarray:
    mean = np.mean(eeg_window, axis=1, keepdims=True)
    std = np.std(eeg_window, axis=1, keepdims=True)
    std = np.where(std == 0, 1.0, std)
    return (eeg_window - mean) / std


def _prepare_eeg_window(eeg_window: np.ndarray, n_channels: int) -> np.ndarray:
    if eeg_window.ndim != 2:
        raise ValueError("EEG window must be a 2D array (channels, time).")
    if eeg_window.shape[0] != n_channels and eeg_window.shape[1] == n_channels:
        eeg_window = eeg_window.T
    if eeg_window.shape[0] != n_channels:
        raise ValueError(f"Expected {n_channels} EEG channels, got shape {eeg_window.shape}.")
    return eeg_window


def _build_feature_config(config: Dict) -> EEGFeatureConfig:
    feat_cfg = config.get("eeg_feature_config", {})
    return EEGFeatureConfig(
        bands=feat_cfg.get("bands"),
        include_relative=feat_cfg.get("include_relative", True),
        include_ratios=feat_cfg.get("include_ratios", True),
        include_theta_beta=feat_cfg.get("include_theta_beta", True),
        include_spectral_entropy=feat_cfg.get("include_spectral_entropy", True),
        include_hjorth=feat_cfg.get("include_hjorth", True),
        include_time_stats=feat_cfg.get("include_time_stats", False),
        region_agg=feat_cfg.get("region_agg", False),
    )


def predict_window(
    model_dir: str,
    eeg_window: np.ndarray,
    eye_features: Optional[np.ndarray] = None,
    eye_quality: Optional[float] = None,
) -> Tuple[float, str]:
    """Run inference on a single window.

    Args:
        model_dir: Directory with saved model and config.
        eeg_window: Array of shape (channels, time).
        eye_features: Optional array of shape (n_features,).
        eye_quality: Optional quality score for gated fusion.
    """
    model_dir = Path(model_dir)
    config = load_json(model_dir / "config.json")
    model_type = config["model_type"]

    eeg_window = _prepare_eeg_window(eeg_window, len(config["eeg_channels"]))
    if config.get("eeg_zscore", True):
        eeg_window = zscore_per_window(eeg_window)
    if config.get("bandpass") or config.get("notch"):
        eeg_window = preprocess_eeg(
            eeg_window.T,
            config["sample_rate"],
            tuple(config["bandpass"]) if config.get("bandpass") else None,
            config.get("notch"),
        ).T

    eeg_feat_config = _build_feature_config(config)
    eeg_features, _ = compute_eeg_features(
        eeg_window[None, :, :],
        config["sample_rate"],
        config.get("eeg_channels"),
        eeg_feat_config,
    )
    if eye_features is not None:
        expected = len(config.get("eye_feature_names", []))
        if expected and eye_features.shape[0] != expected:
            raise ValueError(f"Expected {expected} eye features, got {eye_features.shape[0]}.")

    if model_type == "eeg":
        model = load_model(model_dir / "model.joblib")
        prob = float(model.predict_proba(eeg_features)[:, 1][0])

    elif model_type == "eye":
        if eye_features is None:
            raise ValueError("Eye-only model requires eye features.")
        model = load_model(model_dir / "model.joblib")
        prob = float(model.predict_proba(eye_features.reshape(1, -1))[:, 1][0])

    elif model_type == "early_fusion":
        if eye_features is None:
            raise ValueError("Early fusion requires eye features.")
        model = load_model(model_dir / "model.joblib")
        fused = np.concatenate([eeg_features, eye_features.reshape(1, -1)], axis=1)
        prob = float(model.predict_proba(fused)[:, 1][0])

    elif model_type == "late_fusion":
        if eye_features is None:
            raise ValueError("Late fusion requires eye features.")
        eeg_model = load_model(model_dir / "eeg_model.joblib")
        eye_model = load_model(model_dir / "eye_model.joblib")
        eeg_prob = float(eeg_model.predict_proba(eeg_features)[:, 1][0])
        eye_prob = float(eye_model.predict_proba(eye_features.reshape(1, -1))[:, 1][0])
        prob = 0.5 * (eeg_prob + eye_prob)

    elif model_type == "gated_fusion":
        if eye_features is None:
            raise ValueError("Gated fusion requires eye features.")
        if eye_quality is None:
            raise ValueError("Gated fusion requires eye_quality value.")
        eeg_model = load_model(model_dir / "eeg_model.joblib")
        early_model = load_model(model_dir / "early_model.joblib")
        eeg_prob = float(eeg_model.predict_proba(eeg_features)[:, 1][0])
        fused = np.concatenate([eeg_features, eye_features.reshape(1, -1)], axis=1)
        early_prob = float(early_model.predict_proba(fused)[:, 1][0])
        threshold = float(config.get("eye_quality_threshold", 0.5))
        prob = eeg_prob if eye_quality < threshold else early_prob

    else:
        raise ValueError(f"Unknown model type: {model_type}")

    state = "DRIFTING" if prob >= 0.5 else "ATTENTIVE"
    return prob, state


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run inference on a single EEG window")
    parser.add_argument("--model_dir", type=str, required=True)
    parser.add_argument("--eeg_npy", type=str, required=True)
    parser.add_argument("--eye_npy", type=str, default=None)
    parser.add_argument("--eye_quality", type=float, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    eeg_window = np.load(args.eeg_npy)
    eye_features = np.load(args.eye_npy) if args.eye_npy else None
    prob, state = predict_window(args.model_dir, eeg_window, eye_features, args.eye_quality)
    print({"probability": prob, "state": state})


if __name__ == "__main__":
    main()
