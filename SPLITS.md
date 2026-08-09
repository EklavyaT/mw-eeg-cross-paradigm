# Exact split definitions

All randomness uses `SEED = 42`. Every split below is fully determined by the data and this seed.

## ROAMM (13 subjects, 60,890 windows)

**Within-subject, leave-one-run-out (Table II, Sec. IV-B).** For each of the 6 high-MW subjects (s10180, s10014, s10153, s10117, s10125, s10100), each of the subject's 5 runs serves once as the test fold; all windows of the remaining runs form the training fold. No window overlap exists across runs, so no leakage from the 0.5 s stride is possible.

**Cross-subject (Table I).** `sklearn.model_selection.GroupKFold(n_splits=5)` over all 60,890 windows with subject IDs as groups, all 13 subjects. GroupKFold is deterministic (no shuffling): groups are assigned to folds by descending group size.

**Per-band within-subject (Table V, ROAMM column).** Same leave-one-run-out folds as Table II, with single-band covariance features.

## Tang & Li 2023 (14 subjects, 56 block files)

**Within-subject, 5-fold stratified (Table III, "5-fold stratified").** Per subject: `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` over that subject's epochs, matching the original benchmark's protocol. Epochs from the same stimulus block can appear in both training and test folds; this protocol is reported for comparability only.

**Within-subject, cross-block (Table III, "cross-block"; the leakage-controlled protocol).** Per subject: 2 folds. Fold k (k in {1,2}) tests on block k of both conditions (files `subXX_1_k` and `subXX_2_k`) and trains on the other block of both conditions. No test epoch shares a stimulus block with any training epoch. Fold membership is read directly from the release's file names (`subXX_<task>_<block>.set_fea.mat`, task 1 = focused learning, task 2 = future planning).

**Cross-subject, LOSO (Table IV).** `LeaveOneGroupOut` with subject IDs as groups: 14 folds, each testing on one held-out subject.

**Riemannian alignment variant.** Identical LOSO folds; each subject's covariances (train and test subjects alike) are whitened by that subject's own Frechet mean per band before tangent projection. The whitening uses only unlabeled test-subject data.

## Cross-dataset transfer

Train on all Tang & Li epochs, test on all ROAMM windows, using the 8 channels common to both datasets (F3, F4, T3/T7, C3, C4, T4/T8, O1, O2). Tangent-space parameters are fit on the training dataset only. The alignment variant re-centers per subject in both datasets before projection.

## Statistical procedures (Sec. IV-B)

Per model: one-sample t-test of the 6 per-subject AUROCs against 0.5 (two-sided) and an exact two-sided Wilcoxon signed-rank test; Holm-Bonferroni correction across the 7 models of Table II. Per-subject 95% CIs: mean +/- t(0.975, 4) * sd / sqrt(5) over the 5 leave-one-run-out folds. Permutation tests: 100 label shuffles, p = proportion of null AUROCs >= observed.
