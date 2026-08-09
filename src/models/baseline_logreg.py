"""Classical ML models for EEG and eye-tracking features."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.utils.class_weight import compute_sample_weight


def build_pipeline(
    model_name: str,
    class_weight: str = "balanced",
    random_state: int = 42,
    calibrate: bool = False,
    logreg_c: float = 1.0,
) -> Tuple[Pipeline, bool]:
    """Build a sklearn pipeline and return whether it needs sample weights.

    Returns:
        (pipeline, needs_sample_weight)
    """
    steps = [("imputer", SimpleImputer(strategy="median"))]

    needs_sample_weight = False
    if model_name == "logreg":
        steps.append(("scaler", StandardScaler()))
        clf = LogisticRegression(
            max_iter=2000,
            class_weight=class_weight,
            solver="lbfgs",
            C=logreg_c,
        )
        if calibrate:
            clf = CalibratedClassifierCV(clf, method="sigmoid", cv=3)
    elif model_name == "linear_svm":
        steps.append(("scaler", StandardScaler()))
        base = LinearSVC(class_weight=class_weight)
        clf = CalibratedClassifierCV(base, method="sigmoid", cv=3)
    elif model_name == "hist_gb":
        clf = HistGradientBoostingClassifier(random_state=random_state)
        if calibrate:
            clf = CalibratedClassifierCV(clf, method="sigmoid", cv=3)
        needs_sample_weight = True
    else:
        raise ValueError(f"Unknown model_name: {model_name}")

    steps.append(("clf", clf))
    return Pipeline(steps), needs_sample_weight


def fit_pipeline(
    model: Pipeline,
    X: np.ndarray,
    y: np.ndarray,
    class_weight: str = "balanced",
    needs_sample_weight: bool = False,
) -> Pipeline:
    """Fit a pipeline with optional sample weighting."""
    if needs_sample_weight:
        sample_weight = compute_sample_weight(class_weight=class_weight, y=y)
        model.fit(X, y, clf__sample_weight=sample_weight)
    else:
        model.fit(X, y)
    return model


def predict_proba(model: Pipeline, X: np.ndarray) -> np.ndarray:
    """Return probabilities for the positive class."""
    probs = model.predict_proba(X)
    return probs[:, 1]


def save_model(model: Pipeline, path: str | Path) -> None:
    """Persist a scikit-learn model to disk."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)


def load_model(path: str | Path) -> Pipeline:
    """Load a scikit-learn model from disk."""
    return joblib.load(path)
