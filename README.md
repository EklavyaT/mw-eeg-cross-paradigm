# Understanding the Generalization Limits of EEG-Based Mind-Wandering Detection

Code, exact split definitions, seeds, and results for the IEEE HealthCom 2026 paper:

> E. Tomar, H. Rengan, and V. Pangracious, "Understanding the Generalization Limits of EEG-Based Mind-Wandering Detection: A Trustworthy Cross-Paradigm Study Across Reading and Video-Watching," IEEE HealthCom, 2026.

The paper benchmarks Riemannian covariance features for mind-wandering (MW) detection on two public EEG datasets, ROAMM (naturalistic reading) and Tang & Li 2023 (video watching), under uniformly leakage-controlled evaluation protocols.

## Repository layout

```
src/                      Pipeline library: dataset loaders, feature extraction, models
  datasets/roamm_dataset.py       ROAMM windowing (2 s windows, 0.5 s stride, first-pass reading)
  datasets/tang_li_dataset.py     Tang & Li loader (tracks subject, task, and block per epoch)
  features/riemannian_features.py Per-band Ledoit-Wolf covariances + tangent projection
  features/eeg_features.py        Spectral features (969/window)
  features/complexity_features.py Complexity features (25/window)
notebooks/                Google Colab notebooks (main training runs)
  colab_riemannian_training.ipynb        ROAMM: all nine models, cross-subject + within-subject
  colab_tang_li_evaluation.ipynb         Tang & Li: stratified within-subject + LOSO
  colab_camera_ready_experiments.ipynb   Camera-ready: Kitchen Sink predictions + grouped
                                         permutation importance, ROAMM cross-subject alignment,
                                         cross-dataset transfer alignment
experiments/              Camera-ready revision experiments (standalone scripts)
  tang_block_cv.py        Leakage-controlled cross-block CV vs stratified 5-fold (Tables III, V)
  tang_loso_alignment.py  Tang & Li LOSO with per-subject Riemannian re-centering
  roamm_group_stats.py    t-tests, exact Wilcoxon, Holm-Bonferroni, per-subject CIs (Sec. IV-B)
  calibration_metrics.py  Brier score and 10-bin ECE
  make_fig1.py            Regenerates Fig. 1
results/                  All result files backing the paper's tables and figures
data/                     Download instructions and the exact ROAMM file inventory used
```

## Data

Neither dataset is redistributed here. Download from OSF:

- ROAMM: https://osf.io/kmvgb/ (see `data/download_roamm.md` and `data/ROAMM_INVENTORY.md`; our analyses use the 13-participant release as accessed February 2026; the repository has since been expanded to 44 participants)
- Tang & Li 2023: https://osf.io/7mj5e/ (folder `epo_duration=2_fir`, 56 `.mat` files, one per subject x condition x block)

## Exact splits and seeds

All splits are deterministic given the data and `SEED = 42`; see `SPLITS.md` for the fold-by-fold definitions of every protocol used in the paper (leave-one-run-out, cross-block, GroupKFold, LOSO, stratified 5-fold, cross-dataset).

## Reproducing the paper

| Paper element | How to reproduce |
|---|---|
| Tables I, II (ROAMM nine models) | `notebooks/colab_riemannian_training.ipynb` |
| Table III (stratified vs cross-block) | `experiments/tang_block_cv.py` (set `TANG_DATA`) |
| Table IV (LOSO) | `notebooks/colab_tang_li_evaluation.ipynb` |
| Table V, Fig. 1 (per-band) | `experiments/tang_block_cv.py` + `experiments/make_fig1.py` |
| Sec. IV-B group statistics | `experiments/roamm_group_stats.py results/within_subject_results.json` |
| Sec. IV-C calibration | `experiments/calibration_metrics.py` on saved predictions |
| Sec. IV-E alignment results | `experiments/tang_loso_alignment.py` + `notebooks/colab_camera_ready_experiments.ipynb` |
| Sec. IV-F grouped importance | `notebooks/colab_camera_ready_experiments.ipynb` (Experiment 1) |

Install dependencies with `pip install -r requirements.txt`.

Note on the `experiments/` scripts: they were executed in a checkpointed sandbox with a per-invocation time budget; run them repeatedly or leave `BUDGET_S` unset to run to completion in one invocation. Intermediate covariances are cached under `WORK_DIR` (default `.work`).

## Journal revision: 44-participant ROAMM release

`revision/` holds the code and results for the extended journal manuscript, "Limits of EEG-based mind-wandering detection in video watching and naturalistic reading: a leakage-controlled cross-dataset evaluation" (H. Rengan, V. Pangracious, E. Tomar). See `revision/README.md`.

## Acknowledgment

The authors used Claude (Anthropic) to assist with drafting, editing, and revision-stage analysis engineering; all research design, analysis decisions, and interpretation were performed by the authors.
