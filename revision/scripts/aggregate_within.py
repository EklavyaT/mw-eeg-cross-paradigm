"""Aggregate within-subject results into cohort-level tables and tests."""
import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # the revision/ folder
import glob, json, sys, itertools
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy import stats
from common import ORIG13, ORIG6

RES = sys.argv[1] if len(sys.argv) > 1 else f"{ROOT}/results/within"
R = {os.path.basename(p)[:-5]: json.load(open(p)) for p in glob.glob(f"{RES}/s*.json")}
MAIN = ["riem19", "spectral", "eye", "early_fusion"]
rng = np.random.default_rng(42)


def eligible(s):
    i = R[s]["_info"]
    return i["runs_with_mw"] >= 2 and R[s].get("riem19", {}).get("n_folds", 0) >= 1


COHORTS = {
    "orig6": [s for s in ORIG6 if s in R],
    "orig13_incl": [s for s in ORIG13 if s in R and eligible(s)],
    "all44_incl": [s for s in R if eligible(s)],
}


def holm(ps):
    ps = np.asarray(ps); order = np.argsort(ps); adj = np.empty(len(ps)); run = 0
    for rank, i in enumerate(order):
        run = max(run, min(1, (len(ps) - rank) * ps[i])); adj[i] = run
    return adj.tolist()


def vals(cohort, v, k="auroc"):
    return np.array([R[s][v][k] for s in COHORTS[cohort] if v in R[s] and R[s][v].get("n_folds", 0) > 0])


def boot_ci(x, n=10000):
    b = rng.choice(x, (n, len(x))).mean(1); return [float(np.quantile(b, .025)), float(np.quantile(b, .975))]


out = {"cohorts": {c: dict(n=len(v), subjects=v) for c, v in COHORTS.items()}, "tables": {}, "tests": {}}
variants = sorted({v for s in R for v in R[s] if not v.startswith("_")})
for c in COHORTS:
    tab = {}
    for v in variants:
        a = vals(c, v)
        if len(a) < 2:
            continue
        row = dict(n=len(a), auroc_mean=float(a.mean()), auroc_sd=float(a.std(ddof=1)), auroc_ci95_boot=boot_ci(a),
                   n_above_chance=int((a > 0.5).sum()),
                   t_p=float(stats.ttest_1samp(a, 0.5).pvalue), wilcoxon_p=float(stats.wilcoxon(a - 0.5).pvalue))
        for k in ("ap", "prev", "bal_acc", "sens_mw", "spec_att", "f1_mw", "f1_att", "brier", "ece", "pooled_auroc", "pooled_ap"):
            x = vals(c, v, k); row[k] = float(x.mean())
        row["ap_minus_prev"] = row["ap"] - row["prev"]
        tab[v] = row
    main_present = [v for v in MAIN if v in tab]
    for v, q in zip(main_present, holm([tab[v]["t_p"] for v in main_present])):
        tab[v]["t_p_holm_main"] = q
    out["tables"][c] = tab
    # paired comparisons against the published Riemannian model
    tests = {}
    base = {s: R[s]["riem19"]["auroc"] for s in COHORTS[c] if "riem19" in R[s]}
    for v in ["riem8", "riem19_ica", "riem19_bal", "riem19_pure", "riem19_nogap", "spectral", "early_fusion"]:
        common_s = [s for s in base if v in R[s] and R[s][v].get("n_folds", 0) > 0]
        if len(common_s) < 3:
            continue
        a = np.array([base[s] for s in common_s]); b = np.array([R[s][v]["auroc"] for s in common_s])
        tests[f"riem19_vs_{v}"] = dict(n=len(a), mean_diff=float((b - a).mean()), wilcoxon_p=float(stats.wilcoxon(b, a).pvalue))
    # per-band Friedman + pairwise
    bands = ["band_delta", "band_theta", "band_alpha", "band_beta"]
    ss = [s for s in COHORTS[c] if all(b in R[s] and R[s][b].get("n_folds", 0) > 0 for b in bands)]
    if len(ss) >= 3:
        M = np.array([[R[s][b]["auroc"] for b in bands] for s in ss])
        fr = stats.friedmanchisquare(*M.T)
        pairs = list(itertools.combinations(range(4), 2))
        ps = [stats.wilcoxon(M[:, i], M[:, j]).pvalue for i, j in pairs]
        tests["bands_friedman"] = dict(n=len(ss), chi2=float(fr.statistic), p=float(fr.pvalue),
                                       pairwise_holm={f"{bands[i]} vs {bands[j]}": q for (i, j), q in zip(pairs, holm(ps))})
    # label-shift curve
    shifts = {}
    for k in [-8, -4, 0, 4, 8]:
        v = "riem19" if k == 0 else f"riem19_shift{k}"
        a = vals(c, v)
        if len(a):
            shifts[k * 0.5] = float(a.mean())
    tests["label_shift_seconds_vs_auroc"] = shifts
    out["tests"][c] = tests

json.dump(out, open(f"{RES}_summary.json", "w"), indent=1)
for c in COHORTS:
    print(f"\n=== {c}  N={len(COHORTS[c])}")
    for v, r in out["tables"][c].items():
        print(f"  {v:16s} AUROC {r['auroc_mean']:.3f}±{r['auroc_sd']:.3f} CI[{r['auroc_ci95_boot'][0]:.3f},{r['auroc_ci95_boot'][1]:.3f}] "
              f">0.5:{r['n_above_chance']}/{r['n']} p_t={r['t_p']:.3g} AP {r['ap']:.3f} (prev {r['prev']:.3f}) balacc {r['bal_acc']:.3f} "
              f"sens {r['sens_mw']:.2f} spec {r['spec_att']:.2f} Brier {r['brier']:.3f} ECE {r['ece']:.3f}")
    print("  tests:", json.dumps(out["tests"][c], indent=None)[:1500])
