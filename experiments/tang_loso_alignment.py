"""Resumable Tang LOSO: baseline vs Riemannian re-centering (per-subject whitening).
Stage A: cache per-subject per-band Frechet means + whitened covs.
Stage B: LOSO folds, units = (variant, held-out subject)."""
import os, json, time, glob
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.kernel_approximation import Nystroem
from sklearn.metrics import roc_auc_score
from pyriemann.tangentspace import TangentSpace
from pyriemann.utils.mean import mean_riemann
from pyriemann.utils.base import invsqrtm

T0 = time.time(); BUDGET = int(os.environ.get("BUDGET_S", 10**9))  # was 30 s in the checkpointed sandbox
SEED = 42
WORK = os.environ.get("WORK_DIR", ".work")
COVS = os.path.join(WORK, "covs")
WHIT = os.path.join(WORK, "whitened.npz")
RESJ = os.path.join(WORK, "results", "tang_loso_align.json")
np.random.seed(SEED)
def timeleft(): return BUDGET - (time.time() - T0)

# load covs
cl, yl, sl = [], [], []
for f in sorted(glob.glob(os.path.join(COVS, "*.npz"))):
    z = np.load(f, allow_pickle=True)
    c = z['covs'].astype(np.float64); n = c.shape[0]
    cl.append(c); yl += [0 if str(z['task'])=='1' else 1]*n; sl += ["sub"+str(z['subj'])]*n
covs = np.concatenate(cl); y_all = np.array(yl); s_all = np.array(sl)
subjects = sorted(np.unique(s_all))

# Stage A: whitened covs cache
if not os.path.exists(WHIT):
    wh = np.empty_like(covs)
    for s in subjects:
        m = s_all == s
        for b in range(4):
            M = mean_riemann(covs[m][:, b])
            W = invsqrtm(M)
            wh[m, b] = W @ covs[m][:, b] @ W
        if timeleft() < 3:
            print("STAGEA partial (budget out, restart to redo)"); raise SystemExit
    np.savez_compressed(WHIT, wh=wh.astype(np.float32))
    print("STAGEA COMPLETE")
wh = np.load(WHIT)['wh'].astype(np.float64)

def pipe_lr():
    return Pipeline([('imp', SimpleImputer(strategy='median')), ('sc', StandardScaler()),
                     ('clf', LogisticRegression(C=1.0, class_weight='balanced', max_iter=2000, solver='lbfgs', random_state=SEED))])
def pipe_ny(nc):
    return Pipeline([('imp', SimpleImputer(strategy='median')), ('sc', StandardScaler()),
                     ('ny', Nystroem(kernel='rbf', n_components=nc, random_state=SEED)),
                     ('clf', LogisticRegression(C=1.0, class_weight='balanced', max_iter=2000, solver='lbfgs', random_state=SEED))])

res = json.load(open(RESJ)) if os.path.exists(RESJ) else {}
units = [(v, s) for v in ['baseline', 'recentered'] for s in subjects]
nd = 0
for variant, held in units:
    key = f"{variant}|{held}"
    if key in res: nd += 1; continue
    if timeleft() < 4: print(f"STAGEB {nd}/{len(units)} (budget out)"); raise SystemExit
    X = covs if variant == 'baseline' else wh
    tr, te = s_all != held, s_all == held
    ftr_p, fte_p = [], []
    for b in range(4):
        ts = TangentSpace(); ts.fit(X[tr][:, b])
        ftr_p.append(ts.transform(X[tr][:, b])); fte_p.append(ts.transform(X[te][:, b]))
    ftr, fte = np.hstack(ftr_p), np.hstack(fte_p)
    out = {}
    for cn in ['logreg', 'nystroem']:
        p = (pipe_lr() if cn == 'logreg' else pipe_ny(300))
        p.fit(ftr, y_all[tr])
        prob = p.predict_proba(fte)[:, 1]
        out[cn] = roc_auc_score(y_all[te], prob)
    res[key] = out
    json.dump(res, open(RESJ, 'w'))
    nd += 1
    print(f"  {key}: LR={out['logreg']:.3f} NY={out['nystroem']:.3f} ({timeleft():.0f}s left)")
print(f"STAGEB {nd}/{len(units)} COMPLETE")
