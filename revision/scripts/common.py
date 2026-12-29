"""Shared loaders, pipelines and metrics for the Array revision experiments."""
import glob, json, os, re
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from pyriemann.tangentspace import TangentSpace

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(ROOT, "cache")
ORIG13 = ["s10014", "s10081", "s10089", "s10100", "s10117", "s10125", "s10144", "s10148", "s10153",
          "s10173", "s10177", "s10180", "s10186"]
ORIG6 = ["s10180", "s10014", "s10153", "s10117", "s10125", "s10100"]
BANDS = ["delta", "theta", "alpha", "beta"]
SEED = 42


def svm_pipe(rs=SEED):
    return Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler()),
                     ("nystroem", Nystroem(kernel="rbf", n_components=300, random_state=rs)),
                     ("clf", LogisticRegression(class_weight="balanced", max_iter=2000, solver="lbfgs", random_state=rs))])


def lr_pipe(rs=SEED):
    return Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler()),
                     ("clf", LogisticRegression(class_weight="balanced", max_iter=2000, solver="lbfgs", random_state=rs))])


def subjects_available():
    return sorted({os.path.basename(p).split("_")[0] for p in glob.glob(f"{CACHE}/s*_run*.npz")})


def load_subject(subj, keys=("cov19", "cov8", "cov19_ica", "spec", "eye")):
    out = {k: [] for k in keys}
    meta = {k: [] for k in ("label", "label_frac", "t0", "t1", "page", "spans_gap", "run")}
    for p in sorted(glob.glob(f"{CACHE}/{subj}_run*.npz")):
        run = int(re.search(r"_run(\d+)\.npz", p).group(1))
        z = np.load(p)
        for k in keys:
            if k in z.files:
                out[k].append(z[k])
        for k in ("label", "label_frac", "t0", "t1", "page", "spans_gap"):
            meta[k].append(z[k])
        meta["run"].append(np.full(len(z["label"]), run))
    d = {k: np.concatenate(v) for k, v in out.items() if v}
    d.update({k: np.concatenate(v) for k, v in meta.items()})
    return d


def tangent(cov_tr, cov_te, bands=range(4)):
    tr, te = [], []
    for b in bands:
        ts = TangentSpace().fit(cov_tr[:, b].astype(np.float64))
        tr.append(ts.transform(cov_tr[:, b].astype(np.float64)))
        te.append(ts.transform(cov_te[:, b].astype(np.float64)))
    return np.hstack(tr), np.hstack(te)


def ece(y, p, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for i in range(bins):
        m = (p >= edges[i]) & (p < edges[i + 1] if i < bins - 1 else p <= edges[i + 1])
        if m.any():
            e += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(e)


def fold_metrics(y, p):
    yh = (p >= 0.5).astype(int)
    tp = int(((yh == 1) & (y == 1)).sum()); tn = int(((yh == 0) & (y == 0)).sum())
    fp = int(((yh == 1) & (y == 0)).sum()); fn = int(((yh == 0) & (y == 1)).sum())
    sens = tp / max(tp + fn, 1); spec = tn / max(tn + fp, 1)
    prec1 = tp / max(tp + fp, 1); prec0 = tn / max(tn + fn, 1)
    f1_mw = 2 * prec1 * sens / max(prec1 + sens, 1e-12)
    f1_att = 2 * prec0 * spec / max(prec0 + spec, 1e-12)
    return dict(auroc=float(roc_auc_score(y, p)), ap=float(average_precision_score(y, p)), prev=float(y.mean()),
                bal_acc=(sens + spec) / 2, sens_mw=sens, spec_att=spec, prec_mw=prec1, f1_mw=f1_mw, f1_att=f1_att,
                brier=float(brier_score_loss(y, p)), ece=ece(y, p), n=int(len(y)), n_mw=int(y.sum()))


def summarize_subject(folds):
    """folds: list of (y, p). Paper convention: subject AUROC = mean over evaluable LORO folds."""
    fm = [fold_metrics(y, p) for y, p in folds]
    out = {k: float(np.mean([f[k] for f in fm])) for k in fm[0] if k not in ("n", "n_mw")}
    Y = np.concatenate([y for y, _ in folds]); P = np.concatenate([p for _, p in folds])
    pooled = fold_metrics(Y, P)
    out.update({f"pooled_{k}": v for k, v in pooled.items()})
    out["n_folds"] = len(folds); out["fold_auroc"] = [f["auroc"] for f in fm]
    return out
