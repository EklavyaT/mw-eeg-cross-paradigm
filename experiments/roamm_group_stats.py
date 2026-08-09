"""Group-level statistics for ROAMM within-subject results (camera-ready revision).

Recomputes, from results/within_subject_results.json (per-subject leave-one-run-out
AUROCs produced by the training notebook): one-sample t-tests against chance,
exact Wilcoxon signed-rank tests, Holm-Bonferroni correction across models, and
fold-based 95% CIs per subject. EEGNet is included with its originally computed
p-value (0.058) because per-subject EEGNet AUROCs were not retained.
"""
import json, sys
import numpy as np
from scipy import stats

path = sys.argv[1] if len(sys.argv) > 1 else 'within_subject_results.json'
w = json.load(open(path))
subjects = sorted(w.keys())
models = ['eeg', 'eye', 'early_fusion', 'riemannian_svm', 'riemannian_eye_fusion', 'kitchen_sink']
pvals = {}
for m in models:
    vals = np.array([w[s][m]['auroc_mean'] for s in subjects])
    t, p = stats.ttest_1samp(vals, 0.5)
    wstat, pw = stats.wilcoxon(vals - 0.5, alternative='two-sided', mode='exact')
    pvals[m] = p
    print(f"{m:<22} mean={vals.mean():.3f} t({len(vals)-1})={t:.2f} p={p:.3f} | Wilcoxon W={wstat:.0f} p={pw:.3f}")
pvals['eegnet_original'] = 0.058
items = sorted(pvals.items(), key=lambda x: x[1])
prev = 0
print("\nHolm-Bonferroni:")
for i, (m, p) in enumerate(items):
    adj = min(1.0, max(prev, (len(items) - i) * p)); prev = adj
    print(f"{m:<22} raw={p:.3f} adjusted={adj:.3f}")
tcrit = stats.t.ppf(0.975, 4)
print("\nPer-subject Kitchen Sink fold-based 95% CIs:")
for s in subjects:
    m_, sd, nf = (w[s]['kitchen_sink'][k] for k in ['auroc_mean', 'auroc_std', 'n_folds'])
    h = tcrit * sd / np.sqrt(nf)
    print(f"{s}: {m_:.3f} [{m_-h:.3f}, {m_+h:.3f}]")
