import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # the revision/ folder
import json, glob, numpy as np
from scipy import stats
R = {os.path.basename(p)[:-5]: json.load(open(p)) for p in glob.glob(f'{ROOT}/results/within/s*.json')}
ORIG13 = ["s10014","s10081","s10089","s10100","s10117","s10125","s10144","s10148","s10153","s10173","s10177","s10180","s10186"]
out = {}
for name, subs in [("orig13", ORIG13), ("all44", sorted(R))]:
    base = np.array([R[s]["riem19"]["auroc"] for s in subs])
    for v in ["riem19_shift-8", "riem19_shift-4", "riem19_shift4", "riem19_shift8"]:
        a = np.array([R[s][v]["auroc"] for s in subs])
        out[f"{name}|{v}"] = dict(n=len(a), mean_diff=float((a - base).mean()), n_improved=int((a > base).sum()), wilcoxon_p=float(stats.wilcoxon(a, base).pvalue))
json.dump(out, open(f'{ROOT}/results/label_shift_tests.json', 'w'), indent=1)
for k, v in out.items(): print(k, {kk: round(vv, 4) if isinstance(vv, float) else vv for kk, vv in v.items()})
