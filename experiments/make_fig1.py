"""Regenerates Fig. 1 (per_band_comparison_v2.png).

Inputs (paths relative to repo root, override via argv):
  results/tang_block_cv_results.json   from experiments/tang_block_cv.py
  results/roamm_per_band.json          from the ROAMM training notebook
  results/within_subject_results.json  from the ROAMM training notebook
"""
import json, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

tang_path = sys.argv[1] if len(sys.argv) > 1 else 'results/tang_block_cv_results.json'
pb_path = sys.argv[2] if len(sys.argv) > 2 else 'results/roamm_per_band.json'
ws_path = sys.argv[3] if len(sys.argv) > 3 else 'results/within_subject_results.json'

tang = json.load(open(tang_path))
tsubj = sorted({k.split('|')[2] for k in tang})
roamm_pb = json.load(open(pb_path))
roamm_ws = json.load(open(ws_path))
rsubj = sorted(roamm_ws.keys())

bands = ['delta', 'theta', 'alpha', 'beta', 'all']
band_labels = ['Delta', 'Theta', 'Alpha', 'Beta', 'All bands']

def tang_vals(protocol, cfg):
    return np.array([tang[f'{protocol}|{cfg}|{s}']['logreg']['mean'] for s in tsubj])

fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
rng = np.random.default_rng(0)

ax = axes[0]
x = np.arange(len(bands)); w = 0.38
for off, prot, color, lab in [(-w/2, 'stratified5fold', '#9ecae1', 'Epoch-level stratified CV'),
                              (w/2, 'blockcv', '#2171b5', 'Cross-block CV (leakage-controlled)')]:
    means = [tang_vals(prot, c).mean() for c in bands]
    sds = [tang_vals(prot, c).std() for c in bands]
    ax.bar(x + off, means, w, yerr=sds, color=color, capsize=3, label=lab,
           error_kw={'lw': 0.9}, edgecolor='white')
    for i, c in enumerate(bands):
        v = tang_vals(prot, c)
        ax.scatter(np.full(len(v), x[i] + off) + rng.uniform(-0.07, 0.07, len(v)), v,
                   s=9, color='#08306b', alpha=0.55, zorder=3, linewidths=0)
ax.axhline(0.5, color='gray', ls='--', lw=1)
ax.axhline(0.876, color='crimson', ls=':', lw=1.2)
ax.text(4.45, 0.882, 'Tang 2023\n(0.876)', fontsize=7.5, color='crimson', ha='right', va='bottom')
ax.set_xticks(x); ax.set_xticklabels(band_labels)
ax.set_ylabel('AUROC'); ax.set_ylim(0.3, 1.02)
ax.set_title('Tang & Li 2023 (video watching), within-subject')
ax.legend(fontsize=8, loc='lower right', framealpha=0.9)
ax.grid(axis='y', alpha=0.25)

ax = axes[1]
r_means, r_sds, r_pts = [], [], []
for b in ['delta', 'theta', 'alpha', 'beta']:
    r_means.append(roamm_pb[b]['mean']); r_sds.append(roamm_pb[b]['std'])
    r_pts.append(np.array(roamm_pb[b]['per_subject']))
for model in ['riemannian_svm', 'kitchen_sink']:
    vals = np.array([roamm_ws[s][model]['auroc_mean'] for s in rsubj])
    r_means.append(vals.mean()); r_sds.append(vals.std()); r_pts.append(vals)
labels_r = ['Delta', 'Theta', 'Alpha', 'Beta', 'All bands\n(Riemannian)', 'Kitchen Sink\n(+compl., eye)']
colors_r = ['#a1d99b'] * 4 + ['#31a354', '#006d2c']
xr = np.arange(len(labels_r))
ax.bar(xr, r_means, 0.6, yerr=r_sds, color=colors_r, capsize=3, error_kw={'lw': 0.9}, edgecolor='white')
for i, v in enumerate(r_pts):
    ax.scatter(np.full(len(v), xr[i]) + rng.uniform(-0.1, 0.1, len(v)), v,
               s=12, color='#00441b', alpha=0.65, zorder=3, linewidths=0)
ax.axhline(0.5, color='gray', ls='--', lw=1)
ax.set_xticks(xr); ax.set_xticklabels(labels_r, fontsize=8)
ax.set_ylabel('AUROC'); ax.set_ylim(0.3, 1.02)
ax.set_title('ROAMM (reading), within-subject, leave-one-run-out')
ax.grid(axis='y', alpha=0.25)

plt.tight_layout()
plt.savefig('per_band_comparison_v2.png', dpi=300, bbox_inches='tight')
print('saved per_band_comparison_v2.png')
