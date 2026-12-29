"""Cross-subject 5-fold GroupKFold on ROAMM (13- and 44-subject releases), with and without
per-subject Riemannian re-centring (He & Wu, 2020). Usage: python -I eval_cross.py <cohort> <out_json>"""
import sys, json, warnings, time
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
warnings.filterwarnings("ignore")
import numpy as np
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score, average_precision_score
from pyriemann.utils.mean import mean_riemann
from pyriemann.utils.base import invsqrtm
from common import *

cohort, out = sys.argv[1], sys.argv[2]
subs = ORIG13 if cohort == "orig13" else subjects_available()
C, Y, G = [], [], []
for s in subs:
    d = load_subject(s, keys=("cov19",))
    C.append(d["cov19"]); Y.append(d["label"]); G.append(np.full(len(d["label"]), s))
C = np.concatenate(C).astype(np.float32); Y = np.concatenate(Y).astype(int); G = np.concatenate(G)
print(cohort, C.shape, Y.mean(), flush=True)


def recentre(C, G):
    """In-place per-subject whitening by the subject's Riemannian mean (unlabelled data only)."""
    for s in np.unique(G):
        m = np.where(G == s)[0]
        for b in range(C.shape[1]):
            Cs = C[m, b].astype(np.float64)
            W = invsqrtm(mean_riemann(Cs, maxiter=30))
            C[m, b] = (W @ Cs @ W).astype(np.float32)
    return C


import os
res = json.load(open(out))["results"] if os.path.exists(out) else {}
for variant in ("riem19", "riem19_aligned"):
    if variant in res:
        continue
    t0 = time.time()
    X = recentre(C, G) if variant == "riem19_aligned" else C
    fold_auc, fold_ap, per_subj = [], [], {}
    for tr, te in GroupKFold(5).split(X, Y, G):
        # subsample training windows for tractability of the tangent mean (stratified by subject)
        rng = np.random.default_rng(SEED)
        sub_tr = tr if len(tr) <= 60000 else np.sort(rng.choice(tr, 60000, replace=False))
        Xtr, Xte = tangent(X[sub_tr], X[te])
        m = svm_pipe().fit(Xtr, Y[sub_tr]); p = m.predict_proba(Xte)[:, 1]
        fold_auc.append(float(roc_auc_score(Y[te], p))); fold_ap.append(float(average_precision_score(Y[te], p)))
        for s in np.unique(G[te]):
            mm = G[te] == s
            if len(np.unique(Y[te][mm])) == 2:
                per_subj[s] = float(roc_auc_score(Y[te][mm], p[mm]))
    ps = np.array(list(per_subj.values()))
    res[variant] = dict(fold_auroc_mean=float(np.mean(fold_auc)), fold_auroc_sd=float(np.std(fold_auc)),
                        fold_ap_mean=float(np.mean(fold_ap)), prevalence=float(Y.mean()),
                        per_subject_auroc_mean=float(ps.mean()), per_subject_n=int(len(ps)),
                        per_subject_above_chance=int((ps > 0.5).sum()), fold_auroc=fold_auc, per_subject=per_subj,
                        secs=round(time.time() - t0))
    print(variant, {k: v for k, v in res[variant].items() if k not in ("per_subject", "fold_auroc")}, flush=True)
    json.dump(dict(cohort=cohort, n_subjects=len(subs), n_windows=int(len(Y)), results=res), open(out, "w"), indent=1)
json.dump(dict(cohort=cohort, n_subjects=len(subs), n_windows=int(len(Y)), results=res), open(out, "w"), indent=1)
