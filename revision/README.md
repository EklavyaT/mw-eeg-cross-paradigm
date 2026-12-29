# Revision analyses: 44-participant ROAMM release

Code and results for the revised manuscript:

> H. Rengan, V. Pangracious, and E. Tomar, "Limits of EEG-based mind-wandering detection in video watching and naturalistic reading: a leakage-controlled cross-dataset evaluation."

Place this folder at the root of the repository as `revision/`. The scripts import `src/` and read some files in `results/` from the repository root. All paths are relative to the location of the scripts.

## Layout

| Folder | Contents |
|---|---|
| `scripts/` | Extraction, evaluation, statistics and figure code |
| `results/` | Per-participant and summary results for Study 1 |
| `study2/` | Mixed-model output for Study 2 |
| `figures/` | Figures used in the manuscript |
| `cache/`, `data_dl/` | Created by `run_all.py`; not included |

## Setup

`pip install -r ../requirements.txt`, plus `statsmodels` for `s2_sanity.py`. Study 2 needs R with `lme4` and `lmerTest`. `curl` must be available.

Before running `prep_fixations.py`, download the SUBTLEXus word list and save it as `freq/SUBTLEXus74286wordstextversion.txt`. It is not redistributed here.

## Running order

Run from this folder.

| Step | Command |
|---|---|
| 1. Download recordings and extract features | `python -I scripts/run_all.py` |
| 2. Within-subject evaluation | `python -I scripts/eval_within.py results/within <subject> ...` |
| 3. Summarise within-subject results | `python -I scripts/aggregate_within.py` |
| 4. Label-shift tests | `python -I scripts/shift_test.py` |
| 5. Cross-subject evaluation | `python -I scripts/eval_cross.py all44 results/cross_all44.json` (or `orig13`) |
| 6. Importance and ablation | `python -I scripts/eval_importance.py results/importance <subject> ...` |
| 7. Band tests, video data | `python -I scripts/band_tests_tang.py` |
| 8. Build the fixation table | `python -I scripts/prep_fixations.py` |
| 9. Mixed models | `Rscript scripts/study2_lmm.R orig13 study2/orig13` (or `all44 study2/all44`) |
| 10. Duplication check | `python -I scripts/s2_sanity.py` |
| 11. Figures | `python -I scripts/make_figures.py` |

`make_figures_original_cohort.py` redraws the figures for the 13-participant release and the per-participant video results. `study2_tail.R` runs the robustness, per-participant and ADHD parts of `study2_lmm.R` on their own. `repro_check.py` compares the new pipeline with the earlier six-participant results. `fixcheck.py`, `mwcheck.py`, `peek.py` and `scan_pickle.py` inspect a single recording.

Steps 3, 4, 7 and most of 11 run from the files included here, without the recordings.

## Splits and seeds

The seed is 42. Within-subject evaluation is leave-one-run-out: each run is the test fold once. Cross-subject evaluation is `GroupKFold(n_splits=5)` on participant ID. Folds follow from the data and these settings.

## Data

ROAMM: OpenNeuro ds007629 v1.3.0, `derivatives/synced/`, 44 participants, 220 recordings, listed in `ROAMM_44_INVENTORY.txt`. The original 13 participants are a subset.

The recordings hold one row per 256 Hz sample and repeat the fixation fields on every row. `extract_run.py` recovers one row per fixation. Counting rows as fixations inflates the sample size about 50 times and weights fixations by their duration.

## Notes

- Importance results cover 12 of the 13 original participants; s10173 was not processed.
- `study2/fixations.csv` is not included. Step 8 rebuilds it. Without it, `make_figures.py` skips the Study 2 figure.
- Bootstrap interval limits can differ by about 0.001 between systems, because the draws depend on the order in which files are listed.

The authors used Claude (Anthropic) to help write and run this code. The authors reviewed the code and results and take responsibility for them.
