"""Brier score and 10-bin ECE from saved per-window predictions (y, p arrays)."""
import numpy as np

def ece(y, p, bins=10):
    edges = np.linspace(0, 1, bins + 1); e = 0.0; n = len(y)
    for i in range(bins):
        m = (p >= edges[i]) & (p < edges[i+1] if i < bins - 1 else p <= edges[i+1])
        if m.sum(): e += m.sum()/n * abs(np.mean(y[m]) - np.mean(p[m]))
    return float(e)

def brier(y, p):
    return float(np.mean((np.asarray(p) - np.asarray(y))**2))
