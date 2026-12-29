import sys; import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from safeload import load
import pandas as pd, numpy as np
df = load(sys.argv[1])
print('sfreq', df.sfreq.iloc[0], 'dur_s', len(df)/df.sfreq.iloc[0])
fp = df[df.first_pass_reading==1]
print('first-pass rows', len(fp), 'is_fix rows', int(fp.is_fix.sum()))
print('is_mw rate rows', fp.is_mw.mean())
fx = fp[fp.is_fix==1]
u = fx.drop_duplicates(['fix_L_tStart','fix_R_tStart'])
print('unique fixations (L/R tStart)', len(u))
uL = fx.dropna(subset=['fix_L_tStart']).drop_duplicates('fix_L_tStart'); uR=fx.dropna(subset=['fix_R_tStart']).drop_duplicates('fix_R_tStart')
print('unique L', len(uL), 'unique R', len(uR))
print('mean dur L', uL.fix_L_duration.mean(), 'R', uR.fix_R_duration.mean())
print('rows/fixation', len(fx)/max(len(uL),1))
print(fx[['fix_L_tStart','fix_L_duration','fix_L_fixed_word','fix_L_fixed_word_key','is_mw','mw_onset','mw_offset','page_num','story_name']].drop_duplicates('fix_L_tStart').head(12).to_string())
print(df.is_mw.value_counts(dropna=False)); print(df.first_pass_reading.value_counts(dropna=False))
print(df[['mw_onset','mw_offset','mw_dur']].dropna().drop_duplicates().head())
