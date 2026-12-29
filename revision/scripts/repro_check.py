import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # the revision/ folder
REPO = os.path.dirname(ROOT)  # the repository root
import json
pub = json.load(open(f'{REPO}/results/within_subject_results.json'))
band = json.load(open(f'{REPO}/results/roamm_per_band.json'))
ORIG6 = ["s10180", "s10014", "s10153", "s10117", "s10125", "s10100"]
rows = []
pairs = [("riemannian_svm", "riem19"), ("eeg", "spectral"), ("early_fusion", "early_fusion"), ("eye", "eye")]
out = {}
for s in ORIG6:
    new = json.load(open(f'{ROOT}/results/within/{s}.json'))
    out[s] = {p: (round(pub[s][p]["auroc_mean"], 3), round(new[n]["auroc"], 3)) for p, n in pairs if p in pub[s]}
    print(s, out[s])
import numpy as np
for p, n in pairs:
    a = [out[s][p][0] for s in ORIG6 if p in out[s]]; b = [out[s][p][1] for s in ORIG6 if p in out[s]]
    print(f"{p:16s} published mean {np.mean(a):.3f}  reproduced {np.mean(b):.3f}  max |diff| {np.max(np.abs(np.subtract(a,b))):.3f}")
json.dump(out, open(f'{ROOT}/results/reproduction_check.json', 'w'), indent=1)
