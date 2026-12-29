"""Within-subject leave-one-run-out evaluation for the Array revision.

Usage: python -I eval_within.py <out_json> <subject> [<subject> ...]
Writes per-subject, per-variant results (appends/merges into out_json per subject file).
Variants:
  riem19          published Riemannian SVM (19 ch, 4 bands, 760 feats)        [baseline]
  riem8           Tang-matched 8-channel montage (144 feats)                   [R1.3]
  riem19_ica      after extra eye-tracker-guided ICA                           [R3.2]
  riem19_bal      training set undersampled to 1:1 (5 seeds averaged)         [R1.3 class ratio]
  band_<b>        single-band 19-ch covariances                                 [R4.5, R2.7]
  spectral, eye, early_fusion   logistic-regression baselines                  [Table 2 / R1.6]
  riem19_pure     drop windows with 0 < MW fraction < 1 (train and test)       [R5.3]
  riem19_nogap    drop windows that span a first-pass discontinuity            [pipeline check]
  riem19_shift{k} labels shifted by k windows (0.5 s each) within run         [R5.3]
"""
import sys, json, os, time, warnings
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
warnings.filterwarnings("ignore")
import numpy as np
from common import *

VARIANTS = ["riem19", "riem8", "riem19_ica", "riem19_bal", "band_delta", "band_theta", "band_alpha", "band_beta",
            "spectral", "eye", "early_fusion", "riem19_pure", "riem19_nogap",
            "riem19_shift-8", "riem19_shift-4", "riem19_shift4", "riem19_shift8"]


def shifted_labels(d, k):
    """Label of the window k steps later in the same run (k<0: earlier). NaN where unavailable."""
    y = d["label"].astype(float); out = np.full_like(y, np.nan)
    for r in np.unique(d["run"]):
        idx = np.where(d["run"] == r)[0]
        yr = y[idx]
        if k > 0:
            out[idx[:-k]] = yr[k:]
        elif k < 0:
            out[idx[-k:]] = yr[:k]
    return out


_TCACHE = {}


def cached_tangent(d, cov_name, bands, r):
    """Tangent features for fold r, with the reference mean fit on ALL windows of the training runs
    (unsupervised, training runs only, so no leakage); shared by label-only variants."""
    key = (id(d), cov_name, tuple(bands), r)
    if key not in _TCACHE:
        tr_full = d["run"] != r; te_full = d["run"] == r
        _TCACHE[key] = tangent(d[cov_name][tr_full], d[cov_name][te_full], bands)
    return _TCACHE[key]


def run_variant(d, var, rs=SEED):
    y_all = d["label"].astype(float)
    keep = np.ones(len(y_all), bool)
    if var == "riem19_pure":
        keep = (d["label_frac"] == 0) | (d["label_frac"] == 1)
    if var == "riem19_nogap":
        keep = ~d["spans_gap"]
    if var.startswith("riem19_shift"):
        y_all = shifted_labels(d, int(var.replace("riem19_shift", "")))
        keep = ~np.isnan(y_all)
    folds, runs = [], np.unique(d["run"][keep])
    for r in runs:
        te = keep & (d["run"] == r); tr = keep & (d["run"] != r)
        ytr, yte = y_all[tr].astype(int), y_all[te].astype(int)
        if len(np.unique(yte)) < 2 or len(np.unique(ytr)) < 2:
            continue
        if var in ("spectral", "eye", "early_fusion"):
            X = {"spectral": d["spec"], "eye": d["eye"], "early_fusion": np.hstack([d["spec"], d["eye"]])}[var]
            m = lr_pipe(rs).fit(X[tr], ytr); p = m.predict_proba(X[te])[:, 1]
        else:
            cov = d["cov8"] if var == "riem8" else d["cov19_ica"] if var == "riem19_ica" else d["cov19"]
            bands = [BANDS.index(var[5:])] if var.startswith("band_") else range(4)
            cov_name = "cov8" if var == "riem8" else "cov19_ica" if var == "riem19_ica" else "cov19"
            Xtr_f, Xte_f = cached_tangent(d, cov_name, list(bands), r)
            Xtr, Xte = Xtr_f[keep[d["run"] != r]], Xte_f[keep[d["run"] == r]]
            if var == "riem19_bal":
                ps = []
                for s in range(5):
                    rng = np.random.default_rng(rs + s)
                    pos = np.where(ytr == 1)[0]; neg = np.where(ytr == 0)[0]
                    n = min(len(pos), len(neg))
                    sel = np.concatenate([rng.choice(pos, n, replace=False), rng.choice(neg, n, replace=False)])
                    ps.append(svm_pipe(rs).fit(Xtr[sel], ytr[sel]).predict_proba(Xte)[:, 1])
                p = np.mean(ps, 0)
            else:
                p = svm_pipe(rs).fit(Xtr, ytr).predict_proba(Xte)[:, 1]
        folds.append((yte, p))
    return folds


def main():
    out_dir = sys.argv[1]; subs = sys.argv[2:]
    variants = os.environ.get("VARIANTS", ",".join(VARIANTS)).split(",")
    os.makedirs(out_dir, exist_ok=True)
    for s in subs:
        path = f"{out_dir}/{s}.json"
        res = json.load(open(path)) if os.path.exists(path) else {}
        d = load_subject(s)
        runs_with_mw = int(sum((d["label"][d["run"] == r] == 1).any() for r in np.unique(d["run"])))
        res["_info"] = dict(n_windows=int(len(d["label"])), mw_rate=float(d["label"].mean()),
                            n_runs=int(len(np.unique(d["run"]))), runs_with_mw=runs_with_mw)
        for v in variants:
            if v in res or (v == "riem19_ica" and "cov19_ica" not in d):
                continue
            t = time.time()
            folds = run_variant(d, v)
            res[v] = summarize_subject(folds) if folds else {"n_folds": 0}
            res[v]["secs"] = round(time.time() - t, 1)
            json.dump(res, open(path, "w"))
        print(s, res["_info"], {v: round(res[v].get("auroc", float("nan")), 3) for v in variants if v in res}, flush=True)


if __name__ == "__main__":
    main()
