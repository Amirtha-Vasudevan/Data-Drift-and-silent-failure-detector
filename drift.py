"""Data drift & silent-failure detection for tabular data (pandas)."""
import numpy as np
import pandas as pd
from scipy import stats

# All thresholds live here so benchmark.py can tune them.
CFG = {
    "miss_med": 0.05, "miss_high": 0.15,   # rise in share of missing values
    "sent_med": 0.05, "sent_high": 0.15,   # rise in share of one placeholder value
    "psi_med": 0.10,  "psi_high": 0.25,    # Population Stability Index
    "tvd_med": 0.10,  "tvd_high": 0.20,    # total variation distance (categories)
    "min_rows": 30,
}


def schema_diff(ref, cur):
    rc, cc = set(ref.columns), set(cur.columns)
    common = sorted(rc & cc)
    return {
        "missing_columns": sorted(rc - cc),
        "new_columns": sorted(cc - rc),
        "dtype_changes": {c: [str(ref[c].dtype), str(cur[c].dtype)]
                          for c in common if str(ref[c].dtype) != str(cur[c].dtype)},
    }


def looks_numeric_text(s):
    """True if a text column is mostly numbers stored as text."""
    if pd.api.types.is_numeric_dtype(s):
        return False
    t = s.dropna().astype(str).str.strip()
    t = t[t != ""]
    if len(t) == 0:
        return False
    return bool(pd.to_numeric(t, errors="coerce").notna().mean() > 0.9)


def prepare(ref, cur):
    """Treat 'numbers stored as text' as numeric, and remember it as a note."""
    ref, cur, notes = ref.copy(), cur.copy(), {}
    for c in [c for c in ref.columns if c in cur.columns]:
        r_num = pd.api.types.is_numeric_dtype(ref[c])
        k_num = pd.api.types.is_numeric_dtype(cur[c])
        r_txt, k_txt = looks_numeric_text(ref[c]), looks_numeric_text(cur[c])
        if (r_txt or k_txt) and (r_num or r_txt) and (k_num or k_txt):
            if r_txt and k_txt:
                notes[c] = (0, "numbers stored as text in both datasets (treated as numeric)")
            elif k_txt:
                notes[c] = (2, "numbers stored as text in new data (reference is numeric)")
            else:
                notes[c] = (1, "numbers stored as text in reference data (new data is numeric)")
            ref[c] = pd.to_numeric(ref[c].astype(str).str.strip(), errors="coerce")
            cur[c] = pd.to_numeric(cur[c].astype(str).str.strip(), errors="coerce")
    return ref, cur, notes


SENTINEL_NUM = [0, -1, -999, 999, 9999]
SENTINEL_STR = ["", "na", "n/a", "nan", "null", "none", "unknown", "?", "-"]


def sentinel_jump(ref, cur):
    """Return (value, increase) for the placeholder whose share rose the most."""
    ref, cur = ref.dropna(), cur.dropna()
    if len(ref) == 0 or len(cur) == 0:
        return None, 0.0
    if pd.api.types.is_numeric_dtype(ref) and pd.api.types.is_numeric_dtype(cur):
        cands, norm = SENTINEL_NUM, (lambda s: s)
    else:
        cands, norm = SENTINEL_STR, (lambda s: s.astype(str).str.strip().str.lower())
    rn, cn = norm(ref), norm(cur)
    best = (None, 0.0)
    for v in cands:
        inc = float((cn == v).mean() - (rn == v).mean())
        if inc > best[1]:
            best = (v, inc)
    return best


def psi_numeric(ref, cur, bins=10):
    ref = pd.to_numeric(ref, errors="coerce").dropna().to_numpy()
    cur = pd.to_numeric(cur, errors="coerce").dropna().to_numpy()
    if len(ref) == 0 or len(cur) == 0:
        return np.nan
    inner = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1))[1:-1])
    if len(inner) == 0:
        return np.nan
    r = np.bincount(np.searchsorted(inner, ref, side="left"), minlength=len(inner) + 1) / len(ref)
    c = np.bincount(np.searchsorted(inner, cur, side="left"), minlength=len(inner) + 1) / len(cur)
    r, c = np.clip(r, 1e-4, None), np.clip(c, 1e-4, None)
    return float(np.sum((c - r) * np.log(c / r)))


def ks_numeric(ref, cur):
    r = pd.to_numeric(ref, errors="coerce").dropna()
    k = pd.to_numeric(cur, errors="coerce").dropna()
    if len(r) == 0 or len(k) == 0:
        return np.nan
    return float(stats.ks_2samp(r, k).statistic)


def scale_hint(ref, cur):
    """If the median jumped by a big factor, hint at a unit change."""
    r, k = ref.dropna(), cur.dropna()
    if len(r) == 0 or len(k) == 0:
        return None
    rm, km = r.median(), k.median()
    if rm == 0 or km == 0:
        return None
    ratio = km / rm
    return ratio if (ratio > 1.5 or 0 < ratio < 0.67) else None
