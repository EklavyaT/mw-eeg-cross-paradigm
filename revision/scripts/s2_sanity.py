import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # the revision/ folder
import pandas as pd, numpy as np, statsmodels.formula.api as smf
d = pd.read_csv(f"{ROOT}/study2/fixations.csv"); o = d[d.orig13 == 1].copy()
o["freq_c"] = o.zipf - o.zipf.mean(); o["len_c"] = o.len - o.len.mean()
print(smf.ols("dur ~ freq_c*mw + len_c", o).fit().summary().tables[1])
# duration-weighted (what sample-row counting does): each fixation repeated ~dur*0.256 times
w = smf.wls("dur ~ freq_c*mw + len_c", o, weights=o.dur).fit()
print("duration-weighted (mimics sample-row duplication):"); print(w.params.round(3).to_dict())
print("weighted mean dur", np.average(o.dur, weights=o.dur).round(1), "unweighted", o.dur.mean().round(1))
o["fbin"] = pd.qcut(o.zipf, 3, labels=["low", "mid", "high"])
t = o.groupby(["fbin", "mw"], observed=True).dur.mean().unstack(); print(t.round(1))
print("freq effect low-high: attentive", round(t.loc["low",0]-t.loc["high",0],1), "MW", round(t.loc["low",1]-t.loc["high",1],1))
