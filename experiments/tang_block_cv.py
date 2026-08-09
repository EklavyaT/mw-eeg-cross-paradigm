"""Resumable Tang & Li experiment worker. Each invocation does <=BUDGET seconds of work.
Stage 1: per-file band covariances -> ~/work/covs/<file>.npz
Stage 2: (protocol, band_config, subject) evaluation units -> checkpointed results JSON."""
import os, re, json, time, glob
import numpy as np
from scipy.io import loadmat
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.kernel_approximation import Nystroem
from sklearn.metrics import roc_auc_score
from pyriemann.estimation import Covariances
from pyriemann.tangentspace import TangentSpace

T0 = time.time(); BUDGET = int(os.environ.get("BUDGET_S", 10**9))  # was 33 s in the checkpointed sandbox
SEED = 42
DATA = os.environ.get("TANG_DATA", "data/tang_li_2023/epo_duration=2_fir")
WORK = os.environ.get("WORK_DIR", ".work")
COVS = os.path.join(WORK, "covs")
RESJ = os.path.join(WORK, "results", "tang_results.json")
PREDD = os.path.join(WORK, "results", "preds")
os.makedirs(PREDD, exist_ok=True)
np.random.seed(SEED)

def timeleft(): return BUDGET - (time.time() - T0)

# ---------- Stage 1 ----------
files = sorted(glob.glob(os.path.join(DATA, "*.mat")))
cov_est = Covariances(estimator='lwf')
done1 = 0
for f in files:
    base = os.path.basename(f).split('.')[0]
    outp = os.path.join(COVS, base + ".npz")
    if os.path.exists(outp):
        done1 += 1; continue
    if timeleft() < 6:
        print(f"STAGE1 {done1}/{len(files)} (budget out)"); raise SystemExit
    m = re.match(r"sub(\d+)_(\d+)_(\d+)", base)
    mat = loadmat(f); fea = mat['fea'][0][0]
    per_band = [cov_est.fit_transform(fea[b].transpose(2,0,1).astype(np.float64)) for b in range(4)]
    np.savez_compressed(outp, covs=np.stack(per_band, axis=1).astype(np.float32),
                        subj=m.group(1), task=m.group(2), block=m.group(3))
    done1 += 1
print(f"STAGE1 {done1}/{len(files)} COMPLETE")

# ---------- Load all covs ----------
cl, yl, sl, bl = [], [], [], []
for f in sorted(glob.glob(os.path.join(COVS, "*.npz"))):
    z = np.load(f, allow_pickle=True)
    c = z['covs'].astype(np.float64); n = c.shape[0]
    cl.append(c)
    yl += [0 if str(z['task']) == '1' else 1] * n
    sl += ["sub" + str(z['subj'])] * n
    bl += [str(z['block'])] * n
covs = np.concatenate(cl); y_all = np.array(yl); s_all = np.array(sl); b_all = np.array(bl)

# ---------- Stage 2 ----------
results = json.load(open(RESJ)) if os.path.exists(RESJ) else {}
BAND_CONFIGS = {'all': [0,1,2,3], 'delta': [0], 'theta': [1], 'alpha': [2], 'beta': [3]}
subjects = sorted(np.unique(s_all))

def tangent_feats(ctr, cte, bidx):
    trp, tep = [], []
    for b in bidx:
        ts = TangentSpace(); ts.fit(ctr[:, b])
        trp.append(ts.transform(ctr[:, b])); tep.append(ts.transform(cte[:, b]))
    return np.hstack(trp), np.hstack(tep)

def logreg_pipe():
    return Pipeline([('imp', SimpleImputer(strategy='median')), ('sc', StandardScaler()),
                     ('clf', LogisticRegression(C=1.0, class_weight='balanced', max_iter=2000,
                                                solver='lbfgs', random_state=SEED))])
def nys_pipe(nc):
    return Pipeline([('imp', SimpleImputer(strategy='median')), ('sc', StandardScaler()),
                     ('ny', Nystroem(kernel='rbf', n_components=nc, random_state=SEED)),
                     ('clf', LogisticRegression(C=1.0, class_weight='balanced', max_iter=2000,
                                                solver='lbfgs', random_state=SEED))])

units = [(p, c, s) for p in ['stratified5fold', 'blockcv'] for c in BAND_CONFIGS for s in subjects]
ndone = 0
for (prot, cfg, subj) in units:
    key = f"{prot}|{cfg}|{subj}"
    if key in results:
        ndone += 1; continue
    if timeleft() < 5:
        print(f"STAGE2 {ndone}/{len(units)} (budget out)"); raise SystemExit
    mask = s_all == subj
    sc_, sy, sb = covs[mask], y_all[mask], b_all[mask]
    if prot == 'stratified5fold':
        folds = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(sc_, sy))
    else:
        folds = []
        for held in ['1', '2']:
            te, tr = np.where(sb == held)[0], np.where(sb != held)[0]
            if len(set(sy[te])) == 2 and len(set(sy[tr])) == 2:
                folds.append((tr, te))
    res = {'logreg': [], 'nystroem': []}
    pred = {'y': [], 'p_logreg': [], 'p_nystroem': []}
    for tr, te in folds:
        ftr, fte = tangent_feats(sc_[tr], sc_[te], BAND_CONFIGS[cfg])
        pred['y'] += sy[te].tolist()
        for cn in ['logreg', 'nystroem']:
            pipe = logreg_pipe() if cn == 'logreg' else nys_pipe(min(300, len(tr)))
            pipe.fit(ftr, sy[tr])
            p = pipe.predict_proba(fte)[:, 1]
            res[cn].append(roc_auc_score(sy[te], p))
            pred['p_' + cn] += p.tolist()
    results[key] = {c: {'fold_aurocs': res[c], 'mean': float(np.mean(res[c]))} for c in res}
    np.savez_compressed(os.path.join(PREDD, key.replace('|', '__') + '.npz'),
                        y=np.array(pred['y']), p_logreg=np.array(pred['p_logreg']),
                        p_nystroem=np.array(pred['p_nystroem']))
    json.dump(results, open(RESJ, 'w'))
    ndone += 1
print(f"STAGE2 {ndone}/{len(units)} COMPLETE")
