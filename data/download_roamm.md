# ROAMM download instructions

ROAMM (Reading Observed At Mindless Moments) is hosted on OSF. The dataset includes
processed pandas `.pkl` files with EEG + eye-tracking + labels per subject/run.

1) Visit the OSF project page:
   https://osf.io/kmvgb/overview

2) Download the processed data bundle (look for processed `.pkl` files).

3) Place files under the following layout (flexible):

```
Dyslexia-ADHD-Diagnosis-Correction/
  data/
    roamm/
      processed/
        sub-001_run-1.pkl
        sub-001_run-2.pkl
        sub-002_run-1.pkl
        ...
```

Notes:
- The loader searches recursively under `data/roamm/` for `.pkl` files.
- Each `.pkl` should be a pandas DataFrame with EEG channels, eye-tracking columns,
  and labels including `is_mw` and `first_pass_reading`.
- If your file naming differs, ensure `subject_id` exists as a column, or the loader
  can infer it from the filename (patterns like `sub-001`).
- Expected eye columns include gaze x/y, pupil size, and fixation/saccade/blink flags.
  The loader tries to auto-detect common column names.

Reference code and documentation:
- Helper repo: https://github.com/GlassBrainLab/ROAMM
