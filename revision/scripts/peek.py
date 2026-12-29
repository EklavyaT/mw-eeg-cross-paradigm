import sys; import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from safeload import load
import pandas as pd
df = load(sys.argv[1])
print(type(df), df.shape)
print(list(df.columns))
print(df.dtypes.value_counts())
pd.set_option('display.width',250)
print(df.iloc[[0,1000,50000]].T.to_string()[:5000])
