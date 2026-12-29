"""Permutation importance and regional ablation strictly under leave-one-run-out (R1.6, R3.4).

Usage: python -I eval_importance.py <out_dir> <subject> [...]
  A) Early-Fusion LogReg (969 spectral + 9 eye): per-feature and grouped permutation importance,
     computed on the held-out run only (10 repeats), averaged over folds.
  B) Regional ablation: retrain Early Fusion with each region's spectral features removed / alone.
  C) Riemannian SVM (19 ch): band-group permutation importance on held-out runs.
"""
import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # the revision/ folder
REPO = os.path.dirname(ROOT)  # the repository root
import sys, json, os, glob, warnings
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, REPO)
warnings.filterwarnings("ignore")
import numpy as np
from sklearn.metrics import roc_auc_score
from common import *
from src.features.eeg_features import DEFAULT_REGIONS

meta = json.load(open(sorted(glob.glob(f"{CACHE}/s*_run01_meta.json"))[0]))
SPEC_NAMES = meta["spec_names"]
EYE_NAMES = ["fixation_rate", "saccade_rate", "blink_rate", "pupil_mean", "pupil_std", "pupil_missing_frac",
             "gaze_vel_mean", "gaze_vel_std", "gaze_missing_frac"]
NAMES = SPEC_NAMES + ["eye_" + n for n in EYE_NAMES]
CH2REG = {c.upper(): r for r, chs in DEFAULT_REGIONS.items() for c in chs}


def feat_region(n):
    ch = n.split("_")[0].upper()
    return CH2REG.get(ch, "other")


def feat_family(n):
    for fam in ("rel_", "ratio", "theta_beta", "entropy", "hjorth"):
        if fam in n:
            return {"rel_": "relative_power", "ratio": "band_ratio", "theta_beta": "band_ratio", "entropy": "spectral_entropy", "hjorth": "hjorth"}[fam]
    return "bandpower"


REG = np.array(["eye" if n.startswith("eye_") else feat_region(n) for n in NAMES])
FAM = np.array(["eye" if n.startswith("eye_") else feat_family(n) for n in NAMES])
GROUPS = {f"region:{r}": np.where(REG == r)[0] for r in np.unique(REG)}
GROUPS.update({f"family:{f}": np.where(FAM == f)[0] for f in np.unique(FAM) if f != "eye"})


def perm_drop(model, X, y, cols, rng, reps=10):
    base = roc_auc_score(y, model.predict_proba(X)[:, 1]); drops = []
    for _ in range(reps):
        Xp = X.copy(); perm = rng.permutation(len(X)); Xp[:, cols] = X[perm][:, cols]
        drops.append(base - roc_auc_score(y, model.predict_proba(Xp)[:, 1]))
    return float(np.mean(drops))


def main():
    out_dir = sys.argv[1]; os.makedirs(out_dir, exist_ok=True)
    for s in sys.argv[2:]:
        path = f"{out_dir}/{s}.json"
        if os.path.exists(path):
            continue
        d = load_subject(s, keys=("cov19", "spec", "eye"))
        X = np.hstack([d["spec"], d["eye"]]); y = d["label"].astype(int)
        rng = np.random.default_rng(SEED)
        per_feat, grp, abl_drop, abl_only, band_imp, base_aucs = [], [], [], [], [], []
        for r in np.unique(d["run"]):
            te = d["run"] == r; tr = ~te
            if len(np.unique(y[te])) < 2 or len(np.unique(y[tr])) < 2:
                continue
            m = lr_pipe().fit(X[tr], y[tr])
            base = roc_auc_score(y[te], m.predict_proba(X[te])[:, 1]); base_aucs.append(base)
            per_feat.append([perm_drop(m, X[te], y[te], [j], rng, reps=3) for j in range(X.shape[1])])
            grp.append({g: perm_drop(m, X[te], y[te], idx, rng) for g, idx in GROUPS.items()})
            ad, ao = {}, {}
            for reg in [g for g in GROUPS if g.startswith("region:") and g != "region:other"]:
                idx = GROUPS[reg]; rest = np.setdiff1d(np.arange(X.shape[1]), idx)
                ad[reg] = base - roc_auc_score(y[te], lr_pipe().fit(X[tr][:, rest], y[tr]).predict_proba(X[te][:, rest])[:, 1])
                ao[reg] = roc_auc_score(y[te], lr_pipe().fit(X[tr][:, idx], y[tr]).predict_proba(X[te][:, idx])[:, 1])
            abl_drop.append(ad); abl_only.append(ao)
            Xtr, Xte = tangent(d["cov19"][tr], d["cov19"][te])
            mr = svm_pipe().fit(Xtr, y[tr])
            band_imp.append({b: perm_drop(mr, Xte, y[te], list(range(i * 190, (i + 1) * 190)), rng) for i, b in enumerate(BANDS)})
        if not base_aucs:
            json.dump({"n_folds": 0}, open(path, "w")); continue
        avg = lambda L: {k: float(np.mean([x[k] for x in L])) for k in L[0]}
        res = dict(n_folds=len(base_aucs), base_auroc=float(np.mean(base_aucs)),
                   per_feature=dict(zip(NAMES, np.mean(per_feat, 0).tolist())), grouped=avg(grp),
                   region_drop=avg(abl_drop), region_only=avg(abl_only), riem_band_perm=avg(band_imp))
        json.dump(res, open(path, "w"))
        print(s, res["n_folds"], round(res["base_auroc"], 3), flush=True)


if __name__ == "__main__":
    main()
