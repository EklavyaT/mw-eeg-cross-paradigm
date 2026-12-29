"""Revision figures (static PNG for the manuscript)."""
import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # the revision/ folder
import json, glob, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE, GREY, INK, INK2 = "#257de0", "#f47230", "#9c9c9c", "#191919", "#666666"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6",
                     "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False, "figure.dpi": 150})
OUT = f"{ROOT}/figures"; os.makedirs(OUT, exist_ok=True)

# ---- Fig S2: Study 2 corrected vs duplicated ---------------------------------------------
# Needs study2/fixations.csv, which prep_fixations.py builds from the public recordings.
if os.path.exists(f"{ROOT}/study2/fixations.csv"):
    d = pd.read_csv(f"{ROOT}/study2/fixations.csv"); o = d[d.orig13 == 1].copy()
    o["fbin"] = pd.qcut(o.zipf, 3, labels=["Low", "Mid", "High"])
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2))
    for ax, weighted, title in [(axes[0], False, "(a) One row per fixation (corrected)"),
                                (axes[1], True, "(b) One row per 256 Hz sample (as submitted)")]:
        for mw, col, lab in [(0, BLUE, "Attentive"), (1, ORANGE, "Mind-wandering")]:
            g = o[o.mw == mw].groupby("fbin", observed=True)
            if weighted:
                m = g.apply(lambda x: np.average(x.dur, weights=x.dur)); se = g.dur.sem() * 0
            else:
                m = g.dur.mean(); se = g.dur.sem() * 1.96
            ax.errorbar(range(3), m.values, yerr=se.values, color=col, lw=2, marker="o", ms=6, capsize=3, label=lab,
                        mec="white", mew=1.5)
        ax.set_xticks(range(3)); ax.set_xticklabels(["Low", "Mid", "High"]); ax.set_xlabel("Word frequency (tertile)")
        ax.set_ylabel("Mean fixation duration (ms)"); ax.set_title(title, fontsize=9, loc="left", color=INK)
    axes[0].legend(loc="center right")
    ps_path = f"{ROOT}/study2/all44_per_subject.csv"
    if not os.path.exists(ps_path):
        ps_path = f"{ROOT}/study2/orig13_per_subject.csv"
    if os.path.exists(ps_path):
        ps = pd.read_csv(ps_path).dropna().sort_values("est").reset_index(drop=True)
        ax = axes[2]
        cols = [ORANGE if a == 1 else BLUE for a in ps.adhd]
        ax.errorbar(ps.est, range(len(ps)), xerr=1.96 * ps.se, fmt="none", ecolor=GREY, lw=1)
        ax.scatter(ps.est, range(len(ps)), c=cols, s=18, zorder=3, edgecolors="white", linewidths=0.8)
        ax.axvline(0, color=INK2, lw=1, ls="--"); ax.set_yticks([])
        ax.set_xlim(-22, 26); off_note = ""
        for i, r in ps.iterrows():
            if r.est > 26:
                ax.scatter([25.2], [i], marker=">", s=28, color=BLUE if r.adhd == 0 else ORANGE, zorder=4, clip_on=False)
                off_note = f"; arrow = {r.subject}, {r.est:.0f}"
        ax.set_xlabel("Frequency × MW interaction (ms per Zipf)")
        ax.set_title(f"(c) Per subject (N = {len(ps)}{off_note})", fontsize=8, loc="left", color=INK)
        ax.scatter([], [], c=BLUE, s=18, label="No ADHD"); ax.scatter([], [], c=ORANGE, s=18, label="ADHD")
        ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig_study2_corrected.png", dpi=300); plt.close(fig)

# ---- Within-subject per-subject AUROC (44-subject inclusion cohort) ---------------------------
S = json.load(open(f"{ROOT}/results/within_summary.json")) if os.path.exists(f"{ROOT}/results/within_summary.json") else None
R = {os.path.basename(p)[:-5]: json.load(open(p)) for p in glob.glob(f"{ROOT}/results/within/s*.json")}
if S:
    subs = S["cohorts"]["all44_incl"]["subjects"]
    variants = [("riem19", "Riemannian\n19 ch"), ("riem8", "Riemannian\n8 ch (Tang)"), ("riem19_ica", "Riemannian\n+ extra ICA"),
                ("spectral", "Spectral\nLogReg"), ("early_fusion", "Early\nFusion"), ("eye", "Eye\nonly")]
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    rng = np.random.default_rng(0)
    for i, (v, lab) in enumerate(variants):
        a = np.array([R[s][v]["auroc"] for s in subs if v in R[s] and R[s][v].get("n_folds", 0)])
        ax.scatter(i + rng.uniform(-0.18, 0.18, len(a)), a, s=12, color=BLUE, alpha=0.55, edgecolors="none")
        lo, hi = S["tables"]["all44_incl"][v]["auroc_ci95_boot"]
        ax.plot([i - 0.28, i + 0.28], [a.mean()] * 2, color=INK, lw=2)
        ax.plot([i, i], [lo, hi], color=INK, lw=1.2)
        ax.text(i, 0.875, f"{a.mean():.3f}", ha="center", fontsize=8, color=INK)
    ax.axhline(0.5, color=INK2, ls="--", lw=1)
    ax.set_xticks(range(len(variants))); ax.set_xticklabels([l for _, l in variants], fontsize=8)
    ax.set_ylabel("Within-subject AUROC\n(leave-one-run-out)"); ax.set_ylim(0.22, 0.9)
    ax.set_title(f"ROAMM 44-subject release, inclusion cohort (N = {len(subs)}); bars = mean and 95% bootstrap CI",
                 fontsize=9, loc="left", color=INK)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig_within_44.png", dpi=300); plt.close(fig)

    # label-shift curve
    fig, ax = plt.subplots(figsize=(4, 3))
    for c, col, lab in [("orig13_incl", ORANGE, "13-subject release"), ("all44_incl", BLUE, "44-subject release")]:
        sh = S["tests"][c]["label_shift_seconds_vs_auroc"]
        x = sorted(float(k) for k in sh); ax.plot(x, [sh[str(k) if str(k) in sh else k] for k in x], color=col, lw=2,
                                                   marker="o", ms=6, mec="white", mew=1.5, label=lab)
    ax.axhline(0.5, color=INK2, ls="--", lw=1); ax.axvline(0, color=GREY, lw=0.8)
    ax.set_xlabel("Label shift (s; + = later label)"); ax.set_ylabel("Mean within-subject AUROC")
    ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(f"{OUT}/fig_label_shift.png", dpi=300); plt.close(fig)

# ---- Importance under leave-one-run-out ---------------------------------------------------------
I = {os.path.basename(p)[:-5]: json.load(open(p)) for p in glob.glob(f"{ROOT}/results/importance/s*.json")}
I = {k: v for k, v in I.items() if v.get("n_folds", 0)}
if I:
    def avg(key):
        ks = list(next(iter(I.values()))[key]); return {k: float(np.mean([v[key][k] for v in I.values()])) for k in ks}
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.4))
    g = avg("grouped"); items = sorted(g.items(), key=lambda kv: kv[1])
    axes[0].barh(range(len(items)), [v for _, v in items], color=BLUE, height=0.7)
    axes[0].set_yticks(range(len(items))); axes[0].set_yticklabels([k.replace("region:", "").replace("family:", "fam: ") for k, _ in items], fontsize=7)
    axes[0].axvline(0, color=INK2, lw=0.8); axes[0].set_xlabel("AUROC drop when permuted")
    axes[0].set_title("(a) Early Fusion, grouped", fontsize=9, loc="left")
    ro = avg("region_only"); rd = avg("region_drop"); regs = sorted(ro)
    y = np.arange(len(regs))
    axes[1].barh(y + 0.2, [ro[r] - 0.5 for r in regs], height=0.38, color=BLUE, label="Region alone (AUROC − 0.5)")
    axes[1].barh(y - 0.2, [rd[r] for r in regs], height=0.38, color=ORANGE, label="Drop when region removed")
    axes[1].set_yticks(y); axes[1].set_yticklabels([r.replace("region:", "") for r in regs], fontsize=8)
    axes[1].axvline(0, color=INK2, lw=0.8); axes[1].legend(fontsize=7, loc="lower right")
    axes[1].set_title(f"(b) Regional ablation (base {np.mean([v['base_auroc'] for v in I.values()]):.3f})", fontsize=9, loc="left")
    b = avg("riem_band_perm"); axes[2].bar(range(4), [b[k] for k in ["delta", "theta", "alpha", "beta"]], color=BLUE, width=0.6)
    axes[2].set_xticks(range(4)); axes[2].set_xticklabels(["Delta", "Theta", "Alpha", "Beta"]); axes[2].axhline(0, color=INK2, lw=0.8)
    axes[2].set_ylabel("AUROC drop when permuted"); axes[2].set_title("(c) Riemannian model, per band", fontsize=9, loc="left")
    fig.suptitle(f"Permutation importance on held-out runs only (leave-one-run-out, N = {len(I)} subjects)", fontsize=9, x=0.01, ha="left")
    fig.tight_layout(); fig.savefig(f"{OUT}/fig_importance_loro.png", dpi=300); plt.close(fig)
print(sorted(os.listdir(OUT)))
