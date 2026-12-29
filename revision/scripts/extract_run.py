"""Per-run ROAMM feature extraction for the Array revision.

Replicates the published pipeline (src/datasets/roamm_dataset.py + riemannian_features.py):
first-pass rows only, 57 channels, 1-40 Hz Butterworth (filtfilt) on the concatenated
first-pass data, per-recording z-score, 2 s windows / 0.5 s stride, label = MW fraction >= 0.5,
per-window band filtfilt + Ledoit-Wolf covariances.

Additions for the revision:
  cov8      8-channel Tang-matched montage (F3 F4 T7 C3 C4 T8 O1 O2)        [R1.3]
  cov19_ica 19-ch covariances after eye-tracker-guided ICA ocular removal  [R3.2]
  spec      969 spectral features (repo extract_eeg_features)              [R1.6]
  eye       9 eye features from the eye-tracker columns
  metadata  window start/end time, page, gap-spanning flag, label fraction [R5.3]
  fixations unique fixation table (one row per fixation event)             [R1.2]

Usage: python -I extract_run.py <pkl> <out_dir> <subject> <run> [--ica]
"""
import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # the revision/ folder
REPO = os.path.dirname(ROOT)  # the repository root
import sys, time, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
import numpy as np, pandas as pd
if not hasattr(np, "trapz"):
    np.trapz = np.trapezoid  # NumPy 2 compatibility for repo code
from safeload import load
from scipy.signal import butter, filtfilt
from pyriemann.estimation import Covariances
from src.features.eeg_features import apply_bandpass, compute_eeg_features
from src.datasets.roamm_dataset import KNOWN_EEG_CHANNELS

SF = 256
WIN, STRIDE = 512, 128
BANDS = {"delta": (1., 4.), "theta": (4., 8.), "alpha": (8., 13.), "beta": (13., 30.)}
CH19 = ["FP1","FP2","F3","F4","C3","C4","P3","P4","O1","O2","F7","F8","T7","T8","P7","P8","FZ","CZ","PZ"]
CH8 = ["F3","F4","T7","C3","C4","T8","O1","O2"]


def zscore_cols(x):
    m = np.nanmean(x, 0); s = np.nanstd(x, 0); s[s == 0] = 1
    return (x - m) / s


def band_covs(win, idx):
    out = np.empty((len(win), len(BANDS), len(idx), len(idx)), np.float32)
    est = Covariances(estimator="lwf")
    for b, (lo, hi) in enumerate(BANDS.values()):
        bb, aa = butter(4, [lo / (SF / 2), hi / (SF / 2)], btype="band")
        for s in range(0, len(win), 500):
            x = filtfilt(bb, aa, win[s:s + 500][:, idx, :].astype(np.float64), axis=-1)
            out[s:s + 500, b] = est.fit_transform(x)
    return out


def ica_clean(eeg, eye_sig, n_comp=25, seed=42):
    """Eye-tracker-guided ICA: remove ICs whose activation correlates with gaze x/y or blinks.
    eeg: (T, C) filtered + z-scored; eye_sig: (T, k) regressors filtered identically."""
    from sklearn.decomposition import FastICA
    X = np.nan_to_num(eeg)
    ica = FastICA(n_components=n_comp, whiten="unit-variance", max_iter=500, tol=1e-3, random_state=seed)
    ica.fit(X[::2])
    S = ica.transform(X)
    E = np.nan_to_num(zscore_cols(eye_sig))
    Sz = zscore_cols(S)
    r = np.abs(Sz.T @ E) / len(S)  # (n_comp, k)
    rmax = r.max(1)
    z = (rmax - rmax.mean()) / (rmax.std() + 1e-9)
    bad = np.where((rmax > 0.3) | (z > 3))[0]
    bad = bad[np.argsort(-rmax[bad])][:6]
    S[:, bad] = 0
    Xc = ica.inverse_transform(S)
    return Xc, bad.tolist(), rmax.tolist()


def eye_feats(w):
    fixr = np.nanmean(w["is_fix"]); sacr = np.nanmean(w["is_sacc"]); blr = np.nanmean(w["is_blink"])
    p = w["pupil"]; pm = np.nanmean(p) if np.isfinite(p).any() else np.nan
    ps = np.nanstd(p) if np.isfinite(p).any() else np.nan
    pmiss = float(np.mean(~np.isfinite(p)))
    gx, gy = w["gx"], w["gy"]; valid = np.isfinite(gx) & np.isfinite(gy)
    if valid.any():
        sp = np.hypot(np.diff(gx, prepend=gx[0]), np.diff(gy, prepend=gy[0])) * SF
        sp[~valid] = np.nan
        vm, vs = np.nanmean(sp), np.nanstd(sp)
    else:
        vm = vs = np.nan
    return [fixr, sacr, blr, pm, ps, pmiss, vm, vs, float(np.mean(~valid))]


def fixation_table(df, subj, run):
    """One row per fixation event (left eye if present, else right eye)."""
    rows = []
    for eye in ("L", "R"):
        c = f"fix_{eye}_tStart"
        if c not in df.columns:
            rows.append(pd.DataFrame()); continue
        f = df[df[c].notna()].drop_duplicates(c)
        f = pd.DataFrame({
            "eye": eye, "tStart": f[c].astype(float), "dur": f[f"fix_{eye}_duration"].astype(float),
            "word": f[f"fix_{eye}_fixed_word"].astype(object), "word_key": f[f"fix_{eye}_fixed_word_key"].astype(object),
            "is_mw": f["is_mw"].eq(True).astype(int), "first_pass": f["first_pass_reading"].eq(True).astype(int),
            "page": f["page_num"].astype(float), "story": f["story_name"].astype(object),
            "pupil": f[f"fix_{eye}_pupilAvg"].astype(float), "time": f["time"].astype(float)})
        rows.append(f)
    L, R = rows
    use = L if len(L) >= len(R) else R
    use = use.sort_values("tStart").reset_index(drop=True)
    use.insert(0, "run", run); use.insert(0, "subject", subj)
    return use


def cols(df, names):
    return [c for c in names if c in df.columns]


def main():
    pkl, out_dir, subj, run = sys.argv[1:5]
    do_ica = "--ica" in sys.argv
    t0 = time.time()
    df = load(pkl)
    fixt = fixation_table(df, subj, run)
    fixt.to_csv(f"{out_dir}/{subj}_run{run}_fix.csv.gz", index=False)

    fp = df[df["first_pass_reading"].eq(True)].reset_index(drop=True)
    meta = {"subject": subj, "run": run, "n_rows": int(len(df)), "n_fp": int(len(fp)),
            "story": str(df["story_name"].dropna().iloc[0]) if df["story_name"].notna().any() else ""}
    if len(fp) < 600:
        meta["skipped"] = "fewer than 600 first-pass samples"
        json.dump(meta, open(f"{out_dir}/{subj}_run{run}_meta.json", "w")); return

    known = {c.upper() for c in KNOWN_EEG_CHANNELS}
    eeg_cols = [c for c in df.columns if c.upper() in known]
    names = [c.upper() for c in eeg_cols]
    eeg = fp[eeg_cols].to_numpy(float)
    eeg = apply_bandpass(eeg, SF, (1.0, 40.0))
    eeg = zscore_cols(eeg)
    lab = fp["is_mw"].eq(True).to_numpy(float)
    tt = fp["time"].to_numpy(float)
    page = fp["page_num"].to_numpy(float)
    gaze_x = fp[cols(fp, ["blink_interp_LX", "blink_interp_RX"])].mean(1).to_numpy(float)
    gaze_y = fp[cols(fp, ["blink_interp_LY", "blink_interp_RY"])].mean(1).to_numpy(float)
    eyecols = {"is_fix": fp["is_fix"].eq(True).to_numpy(float), "is_sacc": fp["is_sacc"].eq(True).to_numpy(float),
               "is_blink": fp["is_blink"].eq(True).to_numpy(float),
               "pupil": zscore_cols(fp[cols(fp, ["LPupil", "RPupil"])].mean(1).to_numpy(float)[:, None])[:, 0],
               "gx": fp[cols(fp, ["LX", "RX"])].mean(1).to_numpy(float), "gy": fp[cols(fp, ["LY", "RY"])].mean(1).to_numpy(float)}

    starts = np.arange(0, len(fp) - WIN + 1, STRIDE)
    idx = starts[:, None] + np.arange(WIN)[None, :]
    win = eeg[idx].transpose(0, 2, 1).astype(np.float32)  # (n, C, T)
    nanfrac = np.isnan(win).mean((1, 2))
    keep = nanfrac <= 0.1
    starts, idx, win = starts[keep], idx[keep], win[keep]
    win = np.where(np.isnan(win), np.nanmean(win, 2, keepdims=True), win)
    frac = lab[idx].mean(1)
    gap = (np.diff(tt[idx], axis=1) > 1.5 / SF).any(1)

    i19 = [names.index(c) for c in CH19]; i8 = [names.index(c) for c in CH8]
    cov19 = band_covs(win, i19); cov8 = band_covs(win, i8)
    spec, spec_names = compute_eeg_features(win.astype(np.float64), SF, names)
    eye = np.array([eye_feats({k: v[s:s + WIN] for k, v in eyecols.items()}) for s in starts], np.float32)
    res = dict(cov19=cov19, cov8=cov8, spec=spec.astype(np.float32), eye=eye,
               label=(frac >= 0.5).astype(np.int8), label_frac=frac.astype(np.float32),
               t0=tt[starts].astype(np.float64), t1=tt[starts + WIN - 1].astype(np.float64),
               page=page[starts].astype(np.float32), spans_gap=gap)
    if do_ica:
        bb, aa = butter(4, [1 / (SF / 2), 40 / (SF / 2)], btype="band")
        es = np.column_stack([np.nan_to_num(gaze_x, nan=np.nanmean(gaze_x)), np.nan_to_num(gaze_y, nan=np.nanmean(gaze_y)),
                              eyecols["is_blink"]])
        es = filtfilt(bb, aa, es, axis=0)
        clean, bad, rmax = ica_clean(eeg, es)
        wc = clean[idx].transpose(0, 2, 1).astype(np.float32)
        res["cov19_ica"] = band_covs(wc, i19)
        meta["ica_removed"] = bad; meta["ica_rmax"] = [round(x, 3) for x in rmax]
    np.savez_compressed(f"{out_dir}/{subj}_run{run}.npz", **res)
    meta.update(n_windows=int(len(starts)), mw_rate=float(res["label"].mean()), secs=round(time.time() - t0, 1),
                channels=names, spec_names=spec_names if run == "01" else None)
    json.dump(meta, open(f"{out_dir}/{subj}_run{run}_meta.json", "w"))
    print(json.dumps({k: v for k, v in meta.items() if k not in ("channels", "spec_names", "ica_rmax")}))


if __name__ == "__main__":
    main()
