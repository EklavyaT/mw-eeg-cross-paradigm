"""Formal per-band tests on Tang et al. per-subject AUROCs from the repo results (R4.5, R2.7)."""
import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # the revision/ folder
REPO = os.path.dirname(ROOT)  # the repository root
import json, itertools
import numpy as np
from scipy import stats

d = json.load(open(f"{REPO}/results/tang_block_cv_results.json"))
BANDS = ["delta", "theta", "alpha", "beta", "all"]
out = {}


def holm(ps):
    order = np.argsort(ps); adj = np.empty(len(ps)); run = 0
    for rank, i in enumerate(order):
        run = max(run, min(1, (len(ps) - rank) * ps[i])); adj[i] = run
    return adj


for proto in ["stratified5fold", "blockcv"]:
    for clf in ["logreg", "nystroem"]:
        M = {b: np.array([d[f"{proto}|{b}|sub{i:02d}"][clf]["mean"] for i in range(1, 15)]) for b in BANDS}
        means = {b: round(float(M[b].mean()), 3) for b in BANDS}
        fr = stats.friedmanchisquare(*[M[b] for b in BANDS[:4]])
        pairs = list(itertools.combinations(BANDS, 2))
        ps = np.array([stats.wilcoxon(M[a], M[b]).pvalue for a, b in pairs])
        adj = holm(ps)
        vs_chance = {b: float(stats.wilcoxon(M[b] - 0.5, alternative="greater").pvalue) for b in BANDS}
        out[f"{proto}|{clf}"] = dict(means=means, friedman_4bands=dict(chi2=float(fr.statistic), p=float(fr.pvalue)),
            pairwise_wilcoxon_holm={f"{a} vs {b}": dict(p=float(p), p_holm=float(q), median_diff=float(np.median(M[a] - M[b])))
                                    for (a, b), p, q in zip(pairs, ps, adj)},
            vs_chance_wilcoxon_one_sided=vs_chance)
json.dump(out, open(f"{ROOT}/results/tang_band_tests.json", "w"), indent=1)
for k in ["stratified5fold|logreg", "blockcv|logreg"]:
    o = out[k]; print(k, o["means"], "Friedman", round(o["friedman_4bands"]["chi2"], 2), "p=%.4g" % o["friedman_4bands"]["p"])
    for pr, v in o["pairwise_wilcoxon_holm"].items():
        print("   ", pr, "p_holm=%.4f" % v["p_holm"], "med diff %.3f" % v["median_diff"])
