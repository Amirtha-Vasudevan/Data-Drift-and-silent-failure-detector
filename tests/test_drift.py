import numpy as np, pandas as pd
from drift import psi_numeric, sentinel_jump, schema_diff, build_report


def _frame(seed, n=2000):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"x": rng.normal(50, 10, n), "g": rng.choice(["a", "b", "c"], n)})


def test_same_source_low_psi():
    assert psi_numeric(_frame(0)["x"], _frame(1)["x"]) < 0.05


def test_shift_high_psi():
    r = _frame(0)["x"]
    assert psi_numeric(r, r + 10) > 0.25


def test_sentinel_detected():
    r = _frame(0)["x"]
    c = r.copy()
    c.iloc[:400] = -999
    val, inc = sentinel_jump(r, c)
    assert val == -999 and inc > 0.15


def test_missing_column_reported():
    a = _frame(0)
    assert schema_diff(a, a.drop(columns=["g"]))["missing_columns"] == ["g"]


def test_numbers_as_text_high():
    r, c = _frame(0), _frame(1)
    c["x"] = c["x"].astype(str)
    assert build_report(r, c).set_index("column").loc["x", "severity"] == "high"


def test_no_alarm_same_source():
    assert (build_report(_frame(0), _frame(1))["severity"] == "ok").all()
