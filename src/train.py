"""Train Path-A classical models on ROAMM with group-aware holdout."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
from sklearn.model_selection import GroupShuffleSplit

from src.datasets.roamm_dataset import RoammConfig, load_roamm_windows
from src.features.eeg_features import EEGFeatureConfig, compute_eeg_features
from src.models.baseline_logreg import build_pipeline, fit_pipeline, predict_proba, save_model
from src.training import assert_no_group_overlap, tune_gate_threshold
from src.utils import (
    compute_metrics,
    ensure_dir,
    format_metrics,
    plot_confusion_matrix,
    plot_roc_curve,
    save_json,
    set_seed,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train classical EEG/eye-tracking models on ROAMM")
    parser.add_argument("--data_dir", type=str, default="data/roamm")
    parser.add_argument(
        "--model",
        type=str,
        default="eeg",
        choices=["eeg", "eye", "early_fusion", "late_fusion", "gated_fusion"],
    )
    parser.add_argument("--output_dir", type=str, default="outputs/train")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--holdout_frac", type=float, default=0.2)
    parser.add_argument("--clf", type=str, default="logreg", choices=["logreg", "linear_svm", "hist_gb"])
    parser.add_argument("--class_weight", type=str, default="balanced")
    parser.add_argument("--logreg_c", type=float, default=1.0)
    parser.add_argument("--calibrate", action="store_true")
    parser.add_argument("--eye_quality_threshold", type=float, default=0.5)
    parser.add_argument("--bandpass", type=float, nargs=2, default=[1.0, 40.0])
    parser.add_argument("--no_bandpass", action="store_true")
    parser.add_argument("--notch", type=float, default=None)
    parser.add_argument("--label_threshold", type=float, default=0.5)
    parser.add_argument("--max_files", type=int, default=None)
    parser.add_argument("--max_windows", type=int, default=None)
    parser.add_argument("--max_windows_per_file", type=int, default=None)
    parser.add_argument(
        "--eeg_storage_dtype",
        type=str,
        default="float16",
        choices=["float16", "float32", "float64"],
    )
    parser.add_argument("--region_agg", action="store_true")
    parser.add_argument("--include_time_stats", action="store_true")
    parser.add_argument("--no_eeg_zscore", action="store_true")
    parser.add_argument("--no_eye_zscore", action="store_true")
    return parser.parse_args()


def _split_train_test(groups: np.ndarray, holdout_frac: float, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    indices = np.arange(len(groups))
    gss = GroupShuffleSplit(n_splits=1, test_size=holdout_frac, random_state=seed)
    train_idx, test_idx = next(gss.split(indices, groups=groups))
    return train_idx, test_idx


def _save_metrics(out_dir: Path, y_true: np.ndarray, y_prob: np.ndarray) -> Dict:
    metrics = compute_metrics(y_true, y_prob)
    save_json(out_dir / "metrics.json", metrics)
    plot_confusion_matrix(y_true, (y_prob >= 0.5).astype(int), out_dir / "confusion.png")
    plot_roc_curve(y_true, y_prob, out_dir / "roc.png")
    return metrics


def _ensure_two_classes(labels: np.ndarray, split_name: str) -> None:
    unique = np.unique(labels)
    if len(unique) < 2:
        counts = {int(val): int((labels == val).sum()) for val in unique}
        message = (
            f"{split_name} split has only one class: {counts}. "
            "Try adding more data or lowering --label_threshold."
        )
        raise RuntimeError(message)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    bandpass = None if args.no_bandpass else tuple(args.bandpass)
    config = RoammConfig(
        data_dir=args.data_dir,
        bandpass=bandpass,
        notch=args.notch,
        zscore_eeg=not args.no_eeg_zscore,
        zscore_eye=not args.no_eye_zscore,
        label_threshold=args.label_threshold,
        max_files=args.max_files,
        max_windows=args.max_windows,
        max_windows_per_file=args.max_windows_per_file,
        eeg_storage_dtype=args.eeg_storage_dtype,
    )
    data = load_roamm_windows(config)

    train_idx, test_idx = _split_train_test(data.subject_ids, args.holdout_frac, args.seed)
    assert_no_group_overlap(data.subject_ids[train_idx], data.subject_ids[test_idx])
    _ensure_two_classes(data.labels[train_idx], "Train")
    _ensure_two_classes(data.labels[test_idx], "Test")

    needs_eeg = args.model in {"eeg", "early_fusion", "late_fusion", "gated_fusion"}
    needs_eye = args.model in {"eye", "early_fusion", "late_fusion", "gated_fusion"}

    eeg_feat_config = EEGFeatureConfig(
        region_agg=args.region_agg,
        include_time_stats=args.include_time_stats,
    )
    eeg_features = None
    eeg_feature_names = []
    if needs_eeg:
        eeg_features, eeg_feature_names = compute_eeg_features(
            data.eeg_windows,
            data.sample_rate,
            data.eeg_channels,
            eeg_feat_config,
        )
        eeg_feature_names = [f"eeg__{name}" for name in eeg_feature_names]

    eye_features = None
    eye_feature_names = []
    if needs_eye:
        eye_features = data.eye_features
        eye_feature_names = [f"eye__{name}" for name in data.eye_feature_names]

    early_features = None
    early_feature_names = []
    if args.model in {"early_fusion", "late_fusion", "gated_fusion"}:
        early_features = np.concatenate([eeg_features, eye_features], axis=1)
        early_feature_names = eeg_feature_names + eye_feature_names

    out_dir = ensure_dir(Path(args.output_dir) / args.model)

    metrics = {}

    if args.model == "eeg":
        model, needs_weight = build_pipeline(
            args.clf,
            class_weight=args.class_weight,
            random_state=args.seed,
            calibrate=args.calibrate,
            logreg_c=args.logreg_c,
        )
        model = fit_pipeline(
            model,
            eeg_features[train_idx],
            data.labels[train_idx],
            class_weight=args.class_weight,
            needs_sample_weight=needs_weight,
        )
        y_prob = predict_proba(model, eeg_features[test_idx])
        save_model(model, out_dir / "model.joblib")
        metrics = _save_metrics(out_dir, data.labels[test_idx], y_prob)

    elif args.model == "eye":
        model, needs_weight = build_pipeline(
            args.clf,
            class_weight=args.class_weight,
            random_state=args.seed,
            calibrate=args.calibrate,
            logreg_c=args.logreg_c,
        )
        model = fit_pipeline(
            model,
            eye_features[train_idx],
            data.labels[train_idx],
            class_weight=args.class_weight,
            needs_sample_weight=needs_weight,
        )
        y_prob = predict_proba(model, eye_features[test_idx])
        save_model(model, out_dir / "model.joblib")
        metrics = _save_metrics(out_dir, data.labels[test_idx], y_prob)

    elif args.model == "early_fusion":
        model, needs_weight = build_pipeline(
            args.clf,
            class_weight=args.class_weight,
            random_state=args.seed,
            calibrate=args.calibrate,
            logreg_c=args.logreg_c,
        )
        model = fit_pipeline(
            model,
            early_features[train_idx],
            data.labels[train_idx],
            class_weight=args.class_weight,
            needs_sample_weight=needs_weight,
        )
        y_prob = predict_proba(model, early_features[test_idx])
        save_model(model, out_dir / "model.joblib")
        metrics = _save_metrics(out_dir, data.labels[test_idx], y_prob)

    elif args.model == "late_fusion":
        eeg_model, eeg_needs_weight = build_pipeline(
            args.clf,
            class_weight=args.class_weight,
            random_state=args.seed,
            calibrate=args.calibrate or args.clf == "linear_svm",
            logreg_c=args.logreg_c,
        )
        eye_model, eye_needs_weight = build_pipeline(
            args.clf,
            class_weight=args.class_weight,
            random_state=args.seed,
            calibrate=args.calibrate or args.clf == "linear_svm",
            logreg_c=args.logreg_c,
        )
        eeg_model = fit_pipeline(
            eeg_model,
            eeg_features[train_idx],
            data.labels[train_idx],
            class_weight=args.class_weight,
            needs_sample_weight=eeg_needs_weight,
        )
        eye_model = fit_pipeline(
            eye_model,
            eye_features[train_idx],
            data.labels[train_idx],
            class_weight=args.class_weight,
            needs_sample_weight=eye_needs_weight,
        )
        eeg_prob = predict_proba(eeg_model, eeg_features[test_idx])
        eye_prob = predict_proba(eye_model, eye_features[test_idx])
        y_prob = 0.5 * (eeg_prob + eye_prob)
        save_model(eeg_model, out_dir / "eeg_model.joblib")
        save_model(eye_model, out_dir / "eye_model.joblib")
        metrics = _save_metrics(out_dir, data.labels[test_idx], y_prob)

    elif args.model == "gated_fusion":
        eeg_model, eeg_needs_weight = build_pipeline(
            args.clf,
            class_weight=args.class_weight,
            random_state=args.seed,
            calibrate=args.calibrate,
            logreg_c=args.logreg_c,
        )
        early_model, early_needs_weight = build_pipeline(
            args.clf,
            class_weight=args.class_weight,
            random_state=args.seed,
            calibrate=args.calibrate,
            logreg_c=args.logreg_c,
        )
        eeg_model = fit_pipeline(
            eeg_model,
            eeg_features[train_idx],
            data.labels[train_idx],
            class_weight=args.class_weight,
            needs_sample_weight=eeg_needs_weight,
        )
        early_model = fit_pipeline(
            early_model,
            early_features[train_idx],
            data.labels[train_idx],
            class_weight=args.class_weight,
            needs_sample_weight=early_needs_weight,
        )
        eeg_prob = predict_proba(eeg_model, eeg_features[test_idx])
        early_prob = predict_proba(early_model, early_features[test_idx])
        # Compute gate threshold from training data only (no test leak)
        threshold = tune_gate_threshold(data.eye_quality[train_idx], args.eye_quality_threshold)
        y_prob = np.where(data.eye_quality[test_idx] < threshold, eeg_prob, early_prob)
        save_model(eeg_model, out_dir / "eeg_model.joblib")
        save_model(early_model, out_dir / "early_model.joblib")
        metrics = _save_metrics(out_dir, data.labels[test_idx], y_prob)

    else:
        raise ValueError(f"Unknown model type: {args.model}")

    config_payload = {
        "model_type": args.model,
        "clf": args.clf,
        "class_weight": args.class_weight,
        "logreg_c": args.logreg_c,
        "calibrate": bool(args.calibrate),
        "sample_rate": data.sample_rate,
        "window_sec": config.window_sec,
        "stride_sec": config.stride_sec,
        "label_threshold": config.label_threshold,
        "eeg_channels": data.eeg_channels,
        "eeg_feature_names": eeg_feature_names,
        "eye_feature_names": eye_feature_names,
        "early_feature_names": early_feature_names,
        "eeg_feature_config": {
            "region_agg": eeg_feat_config.region_agg,
            "include_time_stats": eeg_feat_config.include_time_stats,
            "include_relative": eeg_feat_config.include_relative,
            "include_ratios": eeg_feat_config.include_ratios,
            "include_theta_beta": eeg_feat_config.include_theta_beta,
            "include_spectral_entropy": eeg_feat_config.include_spectral_entropy,
            "include_hjorth": eeg_feat_config.include_hjorth,
            "bands": eeg_feat_config.bands,
        },
        "bandpass": list(bandpass) if bandpass else None,
        "notch": config.notch,
        "eeg_zscore": config.zscore_eeg,
        "eye_zscore": config.zscore_eye,
        "eye_quality_threshold": args.eye_quality_threshold,
    }
    save_json(out_dir / "config.json", config_payload)

    print(f"Saved to {out_dir}")
    print(f"Metrics: {format_metrics(metrics)}")


if __name__ == "__main__":
    main()
