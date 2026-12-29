"""Figures 1 and 3 of the manuscript (13-participant ROAMM release; Tang et al. 2023)."""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # the revision/ folder
REPO = os.path.dirname(ROOT)  # the repository root
OUT = f"{ROOT}/figures"; os.makedirs(OUT, exist_ok=True)
BLUE, ORANGE = "#4a90d9", "#e8853a"
plt.rcParams.update({"font.size": 10, "axes.axisbelow": True})

# Figure 1: cross-subject AUROC, mean and SD over 5 folds (values of Table 1)
T1 = [("EEG Spectral", .497, .038), ("Eye-Tracking", .499, .063), ("Early Fusion", .499, .038), ("Late Fusion", .493, .038),
      ("Gated Fusion", .499, .038), ("EEGNet", .528, .065), ("Riemannian", .433, .045), ("Riemannian\n+ Eye", .433, .043),
      ("Kitchen Sink", .422, .061)]
fig, ax = plt.subplots(figsize=(9, 3.9))
for i, (_, m, s) in enumerate(T1):
    ax.errorbar(i, m, yerr=s, fmt="o", ms=8, capsize=4, color=ORANGE if i > 5 else BLUE)
    ax.text(i + .12, m, f"{m:.3f}", va="center", fontsize=9)
ax.axhline(.5, color="gray", ls="--", lw=1); ax.set_xlim(-.5, 8.8); ax.set_ylim(.33, .62)
ax.set_xticks(range(9)); ax.set_xticklabels([t[0] for t in T1], rotation=25, ha="right")
ax.set_ylabel("Cross-subject AUROC"); ax.grid(axis="y", alpha=.25)
fig.tight_layout(); fig.savefig(f"{OUT}/model_comparison.png", dpi=300); plt.close(fig)

# Figure 3: per-subject AUROC, epoch-level stratified CV
d = json.load(open(f"{REPO}/results/tang_block_cv_results.json"))
subs = [f"sub{i:02d}" for i in range(1, 15)]; x = np.arange(14)
fig, ax = plt.subplots(figsize=(10, 3.9))
for off, clf, col, lab in [(-.2, "logreg", BLUE, "Riemannian + LogReg"), (.2, "nystroem", ORANGE, "Riemannian + Nyström")]:
    ax.bar(x + off, [d[f"stratified5fold|all|{s}"][clf]["mean"] for s in subs], .4, color=col, label=lab)
ax.axhline(.876, color="red", ls="--", lw=1, label="Tang et al. 2023, reported (0.876)")
ax.axhline(.5, color="gray", ls="--", lw=1, label="Chance")
ax.set_xticks(x); ax.set_xticklabels(subs, rotation=45); ax.set_ylim(.4, 1); ax.set_ylabel("Within-subject AUROC")
ax.grid(axis="y", alpha=.25); ax.legend(ncol=4, fontsize=9, loc="lower center", bbox_to_anchor=(.5, 1.0), frameon=False)
fig.tight_layout(); fig.savefig(f"{OUT}/tang_li_within_subject.png", dpi=300); plt.close(fig)
