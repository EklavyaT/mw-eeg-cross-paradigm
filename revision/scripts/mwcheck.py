import sys; import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from safeload import load
import numpy as np
df = load(sys.argv[1])
fp = df[df.first_pass_reading==True]
print(df.is_mw.dtype, df.first_pass_reading.dtype)
print('fp is_mw counts', fp.is_mw.value_counts(dropna=False).to_dict())
t = fp.time.to_numpy(); d=np.diff(t); print('fp time gaps >1/256*1.5:', int((d>1.5/256).sum()), 'max gap', d.max())
print('pages', fp.page_num.nunique(), 'story', fp.story_name.unique())
# MW episodes relative to first pass
ep = df[['mw_onset','mw_offset']].dropna().drop_duplicates(); print('episodes', len(ep))
