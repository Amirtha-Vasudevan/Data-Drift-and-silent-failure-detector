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


CFG = {
    "miss_med": 0.05, "miss_high": 0.15,   # rise in share of missing values
    "sent_med": 0.05, "sent_high": 0.15,   # rise in share of one placeholder value
    "psi_med": 0.10,  "psi_high": 0.25,    # Population Stability Index
    "tvd_med": 0.10,  "tvd_high": 0.20,    # total variation distance (categories)
    "min_rows": 30,
}


def categorical_drift(ref, cur):
    ref, cur = ref.dropna().astype(str), cur.dropna().astype(str)
    if len(ref) == 0 or len(cur) == 0:
        return {"tvd": np.nan, "new": [], "gone": [], "new_share": 0.0, "gone_share": 0.0}
    cats = sorted(set(ref) | set(cur))
    r = ref.value_counts(normalize=True).reindex(cats, fill_value=0).to_numpy()
    c = cur.value_counts(normalize=True).reindex(cats, fill_value=0).to_numpy()
    new, gone = set(cur) - set(ref), set(ref) - set(cur)
    return {"tvd": float(0.5 * np.abs(r - c).sum()),
            "new": sorted(new), "gone": sorted(gone),
            "new_share": float(cur.isin(new).mean()),
            "gone_share": float(ref.isin(gone).mean())}


def build_report(ref, cur, cfg=None):
    cfg = {**CFG, **(cfg or {})}
    ref, cur, notes = prepare(ref, cur)
    rows = []
    for col in [c for c in ref.columns if c in cur.columns]:
        r, k = ref[col], cur[col]
        issues = []                      # (level, text): 1 = medium, 2 = high
        psi = ks = tvd = miss = np.nan
        if col in notes:
            issues.append(notes[col])
        if len(r) < cfg["min_rows"] or len(k) < cfg["min_rows"]:
            issues.append((1, "too few rows to judge reliably"))

        r_num = pd.api.types.is_numeric_dtype(r)
        k_num = pd.api.types.is_numeric_dtype(k)
        if r_num != k_num:
            issues.append((2, f"type changed ({r.dtype} -> {k.dtype})"))
        else:
            miss = float(k.isna().mean() - r.isna().mean())
            if miss > cfg["miss_med"]:
                issues.append((2 if miss > cfg["miss_high"] else 1,
                               f"missing values up by {miss:.0%}"))
            val, inc = sentinel_jump(r, k)
            if inc > cfg["sent_med"]:
                issues.append((2 if inc > cfg["sent_high"] else 1,
                               f"{val!r} jumped by {inc:.0%} (possible placeholder value)"))
            if r_num and r.nunique() > 10:
                psi, ks = psi_numeric(r, k), ks_numeric(r, k)
                if psi == psi and psi > cfg["psi_med"]:
                    text = f"distribution shifted (PSI={psi:.2f})"
                    hint = scale_hint(r, k)
                    if hint:
                        text += f"; median changed x{hint:.2f}, check for a unit or currency change"
                    issues.append((2 if psi > cfg["psi_high"] else 1, text))
            elif r.nunique() <= 50:
                d = categorical_drift(r, k)
                tvd = d["tvd"]
                if tvd == tvd and tvd > cfg["tvd_med"]:
                    issues.append((2 if tvd > cfg["tvd_high"] else 1,
                                   f"category mix changed (TVD={tvd:.2f})"))
                if d["new"] and d["new_share"] > 0.01:
                    issues.append((1, f"new categories {d['new'][:3]} cover {d['new_share']:.0%} of rows"))
                if d["gone"] and d["gone_share"] > 0.01:
                    issues.append((1, f"categories disappeared {d['gone'][:3]}"))
            else:
                issues.append((0, "high-cardinality column; distribution checks skipped"))

        sev = max([lv for lv, _ in issues], default=0)
        why = "; ".join(t for _, t in sorted(issues, key=lambda x: -x[0])) or "no issue found"
        rows.append({"column": col, "severity": ["ok", "medium", "high"][sev], "why": why,
                     "psi": psi, "ks": ks, "tvd": tvd, "missing_change": miss})
    out = pd.DataFrame(rows)
    out[["psi", "ks", "tvd", "missing_change"]] = out[["psi", "ks", "tvd", "missing_change"]].round(4)
    order = {"high": 0, "medium": 1, "ok": 2}
    return out.sort_values("severity", key=lambda s: s.map(order), kind="stable").reset_index(drop=True)
