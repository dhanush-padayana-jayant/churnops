"""Data-drift monitoring with the Population Stability Index (PSI).

Rule of thumb used here: PSI < 0.1 stable, 0.1-0.25 moderate shift, > 0.25 significant shift.
"""
import numpy as np
import pandas as pd

from .data import CATEGORICAL, NUMERIC


def psi_numeric(ref, new, bins=10):
    ref, new = pd.Series(ref).dropna(), pd.Series(new).dropna()
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(ref, edges)[0] / len(ref)
    n = np.histogram(new, edges)[0] / len(new)
    return _psi(r, n)


def psi_categorical(ref, new):
    cats = sorted(set(pd.Series(ref).dropna()) | set(pd.Series(new).dropna()))
    r = pd.Series(ref).value_counts(normalize=True).reindex(cats, fill_value=0).to_numpy()
    n = pd.Series(new).value_counts(normalize=True).reindex(cats, fill_value=0).to_numpy()
    return _psi(r, n)


def _psi(r, n, eps=1e-4):
    r, n = np.clip(r, eps, None), np.clip(n, eps, None)
    return float(np.sum((n - r) * np.log(n / r)))


def drift_report(reference, new):
    rows = []
    for c in NUMERIC:
        rows.append((c, psi_numeric(reference[c], new[c])))
    for c in CATEGORICAL:
        rows.append((c, psi_categorical(reference[c], new[c])))
    out = pd.DataFrame(rows, columns=["feature", "psi"]).sort_values("psi", ascending=False)
    out["status"] = np.select([out.psi > 0.25, out.psi > 0.1], ["SIGNIFICANT", "moderate"], "stable")
    return out.reset_index(drop=True)
