"""Build the corrected Study 2 fixation table: one row per fixation event (R1.2)."""
import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # the revision/ folder
import glob, re, json, sys, urllib.request, io
import numpy as np, pandas as pd

import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ORIG13

sub = pd.read_csv(f"{ROOT}/freq/SUBTLEXus74286wordstextversion.txt", sep="\t")
sub["w"] = sub["Word"].astype(str).str.lower()
# Zipf (van Heuven et al., 2014): log10((count+1) / (corpus_millions + types_millions)) + 3
N_MIL, TYPES_MIL = 51.0, 74286 / 1e6
sub["zipf"] = np.log10((sub["FREQcount"] + 1) / (N_MIL + TYPES_MIL)) + 3
zipf = dict(zip(sub["w"], sub["zipf"]))

parts = pd.read_csv(io.StringIO(urllib.request.urlopen(
    "https://s3.amazonaws.com/openneuro.org/ds007629/participants.tsv", timeout=60).read().decode()), sep="\t")
parts["subject"] = "s" + parts["participant_id"].str.replace("sub-", "")
adhd = dict(zip(parts["subject"], (parts["adhd"] == "Y").astype(int)))

fx = pd.concat([pd.read_csv(p) for p in sorted(glob.glob(f"{ROOT}/cache/*_fix.csv.gz"))], ignore_index=True)
summary = {"all_fixations": int(len(fx))}
fp = fx[fx["first_pass"] == 1].copy()
summary["first_pass_fixations"] = int(len(fp))
fp["clean"] = fp["word"].astype(str).str.lower().str.replace(r"[^a-z']", "", regex=True).str.strip("'")
fp.loc[fp["word"].isna(), "clean"] = ""
on_word = fp["clean"].str.len() > 0
summary["first_pass_on_word"] = int(on_word.sum())
fp = fp[on_word].copy()
fp["zipf"] = fp["clean"].map(zipf)
types = fp["clean"].unique()
summary["word_types"] = int(len(types)); summary["types_matched_pct"] = float(np.mean([t in zipf for t in types]) * 100)
fp = fp[fp["zipf"].notna()].copy()
fp["len"] = fp["clean"].str.len()
fp["adhd"] = fp["subject"].map(adhd).fillna(0).astype(int)
fp["orig13"] = fp["subject"].isin(ORIG13).astype(int)
summary["analysed_fixations_all44"] = int(len(fp))
summary["analysed_fixations_orig13"] = int(fp["orig13"].sum())
summary["n_subjects"] = int(fp["subject"].nunique())
o = fp[fp.orig13 == 1]
summary["orig13_mw_fixations"] = int(o["is_mw"].sum()); summary["orig13_mw_rate"] = float(o["is_mw"].mean())
summary["orig13_mean_dur"] = float(o["dur"].mean())
# implied sample-row count: every 256 Hz sample during a first-pass fixation is one row in the synced files
f13 = fx[(fx.first_pass == 1) & fx.subject.isin(ORIG13)]
summary["orig13_first_pass_fixation_sample_rows_est"] = int((f13["dur"] / 1000 * 256).sum())
summary["orig13_first_pass_fixations"] = int(len(f13))
summary["per_subject_orig13"] = o.groupby("subject").agg(n=("dur", "size"), n_mw=("is_mw", "sum")).astype(int).to_dict("index")
fp[["subject", "run", "story", "clean", "zipf", "len", "dur", "is_mw", "adhd", "orig13"]].rename(
    columns={"clean": "word", "is_mw": "mw"}).to_csv(f"{ROOT}/study2/fixations.csv", index=False)
json.dump(summary, open(f"{ROOT}/study2/fixation_counts.json", "w"), indent=1)
print(json.dumps({k: v for k, v in summary.items() if k != "per_subject_orig13"}, indent=1))
