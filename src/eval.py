"""Cross-subject evaluation and ablation study for Path-A models."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from sklearn.model_selection import GroupKFold

from src.datasets.roamm_dataset import RoammConfig, load_roamm_windows
from src.features.eeg_features import EEGFeatureConfig, compute_eeg_features
from src.models.baseline_logreg import build_pipeline, fit_pipeline, predict_proba
from src.training import aggregate_predictions, assert_no_group_overlap, tune_gate_threshold
from src.utils import (
    compute_metrics,
    ensure_dir,
    plot_confusion_matrix,
    plot_roc_curve,
    save_json,
    set_seed,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate classical models with cross-subject splits")
    parser.add_argument("--data_dir", type=str, default="data/roamm")
    parser.add_argument("--output_dir", type=str, default="outputs/eval")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--folds", type=int, default=5)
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
    parser.add_argument(
        "--models",
        type=str,
        nargs="+",
        default=["eeg", "eye", "early_fusion", "late_fusion", "gated_fusion"],
    )
    return parser.parse_args()


def _save_fold_outputs(out_dir: Path, y_true: np.ndarray, y_prob: np.ndarray) -> Dict:
    metrics = compute_metrics(y_true, y_prob)
    save_json(out_dir / "metrics.json", metrics)
    plot_confusion_matrix(y_true, (y_prob >= 0.5).astype(int), out_dir / "confusion.png")
    plot_roc_curve(y_true, y_prob, out_dir / "roc.png")
    return metrics


def _has_two_classes(labels: np.ndarray) -> bool:
    return len(np.unique(labels)) >= 2


def _fit_predict(
    model_name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    args: argparse.Namespace,
) -> np.ndarray:
    model, needs_weight = build_pipeline(
        args.clf,
        class_weight=args.class_weight,
        random_state=args.seed,
        calibrate=args.calibrate or args.clf == "linear_svm",
        logreg_c=args.logreg_c,
    )
    model = fit_pipeline(
        model,
        X_train,
        y_train,
        class_weight=args.class_weight,
        needs_sample_weight=needs_weight,
    )
    return predict_proba(model, X_test)


def _aggregate_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    subject_ids: np.ndarray,
    run_ids: np.ndarray,
) -> Dict[str, Dict]:
    metrics = {"window": compute_metrics(y_true, y_prob)}

    subj_true, subj_prob = aggregate_predictions(y_true, y_prob, subject_ids)
    metrics["subject"] = compute_metrics(subj_true, subj_prob)

    run_group = np.array([f"{sub}_run{run}" for sub, run in zip(subject_ids, run_ids)])
    run_true, run_prob = aggregate_predictions(y_true, y_prob, run_group)
    metrics["run"] = compute_metrics(run_true, run_prob)

    return metrics


def _summarize_metrics(results: Dict[str, List[Dict]]) -> Dict[str, Dict]:
    summary: Dict[str, Dict] = {}
    for model_name, metrics_list in results.items():
        agg = {}
        for level in ["window", "subject", "run"]:
            level_metrics = {}
            for key in ["auroc", "f1", "precision", "recall", "accuracy"]:
                vals = np.array([m[level][key] for m in metrics_list], dtype=float)
                level_metrics[key] = {
                    "mean": float(np.nanmean(vals)),
                    "std": float(np.nanstd(vals)),
                }
            agg[level] = level_metrics
        summary[model_name] = agg
    return summary


def _robustness_label_thresholds(
    data,
    eeg_features: np.ndarray,
    args: argparse.Namespace,
    thresholds: List[float],
) -> Dict[str, Dict]:
    """Evaluate EEG-only logistic model across label thresholds."""
    results = {}
    indices = np.arange(len(data.label_fractions))
    gkf = GroupKFold(n_splits=args.folds)

    for thr in thresholds:
        y = (data.label_fractions >= thr).astype(int)
        fold_metrics = []
        for train_idx, test_idx in gkf.split(indices, groups=data.subject_ids):
            assert_no_group_overlap(data.subject_ids[train_idx], data.subject_ids[test_idx])
            if not _has_two_classes(y[train_idx]) or not _has_two_classes(y[test_idx]):
                continue
            y_prob = _fit_predict("eeg", eeg_features[train_idx], y[train_idx], eeg_features[test_idx], args)
            fold_metrics.append(compute_metrics(y[test_idx], y_prob))
        if fold_metrics:
            vals = np.array([m["auroc"] for m in fold_metrics], dtype=float)
            results[str(thr)] = {
                "auroc_mean": float(np.nanmean(vals)),
                "auroc_std": float(np.nanstd(vals)),
                "f1_mean": float(np.nanmean([m["f1"] for m in fold_metrics])),
                "f1_std": float(np.nanstd([m["f1"] for m in fold_metrics])),
            }
        else:
            results[str(thr)] = {
                "auroc_mean": float("nan"),
                "auroc_std": float("nan"),
                "f1_mean": float("nan"),
                "f1_std": float("nan"),
                "note": "skipped_all_folds_missing_classes",
            }
    return results


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    bandpass = None if args.no_bandpass else tuple(args.bandpass)
    config = RoammConfig(
        data_dir=args.data_dir,
        bandpass=bandpass,
        notch=args.notch,
        label_threshold=args.label_threshold,
        max_files=args.max_files,
        max_windows=args.max_windows,
        max_windows_per_file=args.max_windows_per_file,
        eeg_storage_dtype=args.eeg_storage_dtype,
    )
    data = load_roamm_windows(config)

    eeg_feat_config = EEGFeatureConfig(
        region_agg=args.region_agg,
        include_time_stats=args.include_time_stats,
    )
    eeg_features, eeg_feature_names = compute_eeg_features(
        data.eeg_windows,
        data.sample_rate,
        data.eeg_channels,
        eeg_feat_config,
    )

    eye_features = data.eye_features
    early_features = np.concatenate([eeg_features, eye_features], axis=1)

    models = args.models
    results: Dict[str, List[Dict]] = {model: [] for model in models}

    gkf = GroupKFold(n_splits=args.folds)
    indices = np.arange(len(data.labels))

    used_folds = 0
    for fold, (train_idx, test_idx) in enumerate(gkf.split(indices, groups=data.subject_ids)):
        assert_no_group_overlap(data.subject_ids[train_idx], data.subject_ids[test_idx])
        if not _has_two_classes(data.labels[train_idx]) or not _has_two_classes(data.labels[test_idx]):
            print(f"Skipping fold {fold + 1}: missing classes in train/test.")
            continue
        used_folds += 1
        fold_dir = ensure_dir(Path(args.output_dir) / f"fold_{fold + 1}")

        for model_name in models:
            model_dir = ensure_dir(fold_dir / model_name)
            if model_name == "eeg":
                y_prob = _fit_predict(
                    model_name,
                    eeg_features[train_idx],
                    data.labels[train_idx],
                    eeg_features[test_idx],
                    args,
                )

            elif model_name == "eye":
                y_prob = _fit_predict(
                    model_name,
                    eye_features[train_idx],
                    data.labels[train_idx],
                    eye_features[test_idx],
                    args,
                )

            elif model_name == "early_fusion":
                y_prob = _fit_predict(
                    model_name,
                    early_features[train_idx],
                    data.labels[train_idx],
                    early_features[test_idx],
                    args,
                )

            elif model_name == "late_fusion":
                eeg_prob = _fit_predict(
                    "eeg",
                    eeg_features[train_idx],
                    data.labels[train_idx],
                    eeg_features[test_idx],
                    args,
                )
                eye_prob = _fit_predict(
                    "eye",
                    eye_features[train_idx],
                    data.labels[train_idx],
                    eye_features[test_idx],
                    args,
                )
                y_prob = 0.5 * (eeg_prob + eye_prob)

            elif model_name == "gated_fusion":
                eeg_prob = _fit_predict(
                    "eeg",
                    eeg_features[train_idx],
                    data.labels[train_idx],
                    eeg_features[test_idx],
                    args,
                )
                early_prob = _fit_predict(
                    "early_fusion",
                    early_features[train_idx],
                    data.labels[train_idx],
                    early_features[test_idx],
                    args,
                )
                # Compute gate threshold from training fold only (no test leak)
                threshold = tune_gate_threshold(data.eye_quality[train_idx], args.eye_quality_threshold)
                y_prob = np.where(data.eye_quality[test_idx] < threshold, eeg_prob, early_prob)

            else:
                raise ValueError(f"Unknown model: {model_name}")

            metrics = _aggregate_metrics(
                data.labels[test_idx],
                y_prob,
                data.subject_ids[test_idx],
                data.run_ids[test_idx],
            )
            results[model_name].append(metrics)
            _save_fold_outputs(model_dir, data.labels[test_idx], y_prob)

    if used_folds == 0:
        raise RuntimeError("All folds were skipped due to class imbalance. Try more data or adjust label threshold.")

    summary = _summarize_metrics(results)

    robustness = _robustness_label_thresholds(
        data,
        eeg_features,
        args,
        thresholds=[0.4, 0.5, 0.6],
    )

    out_dir = ensure_dir(args.output_dir)
    save_json(out_dir / "summary.json", summary)
    save_json(out_dir / "robustness.json", robustness)

    print("Ablation summary (window-level):")
    for model_name, agg in summary.items():
        metrics_str = ", ".join(
            [
                f"{k}={agg['window'][k]['mean']:.3f}+/-{agg['window'][k]['std']:.3f}"
                for k in ["auroc", "f1", "precision", "recall", "accuracy"]
            ]
        )
        print(f"{model_name}: {metrics_str}")

    print("Robustness (label thresholds):")
    for thr, vals in robustness.items():
        print(f"thr={thr}: auroc={vals['auroc_mean']:.3f}+/-{vals['auroc_std']:.3f}, f1={vals['f1_mean']:.3f}")


if __name__ == "__main__":
    main()
