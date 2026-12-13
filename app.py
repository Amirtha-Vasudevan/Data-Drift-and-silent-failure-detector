import numpy as np, pandas as pd, streamlit as st
from drift import build_report, schema_diff

st.set_page_config(page_title="Data Drift & Silent Failure Detector", layout="wide")


def make_demo():
    """Synthetic data with three silent failures injected (no license issues)."""
    rng = np.random.default_rng(0)
    n = 3000
    def base():
        return pd.DataFrame({
            "tenure_months": rng.integers(1, 72, n),
            "monthly_charges": rng.normal(65, 20, n).round(2),
            "plan": rng.choice(["basic", "standard", "premium"], n, p=[.5, .3, .2]),
            "churned": rng.choice(["Yes", "No"], n, p=[.27, .73]),
        })
    ref, cur = base(), base()
    cur["monthly_charges"] = cur["monthly_charges"].astype(float)
    cur.loc[cur.sample(frac=0.2, random_state=1).index, "monthly_charges"] = -999   # placeholder
    cur["plan"] = cur["plan"].replace("premium", "PREMIUM")                          # renamed category
    cur["tenure_months"] = cur["tenure_months"] * 30                                 # months -> days
    return ref, cur


st.title("Data Drift & Silent Failure Detector")
st.caption("Compare an old and a new dataset and see which columns changed, and why it matters.")

use_demo = st.sidebar.checkbox("Use demo data")
ref_f = st.sidebar.file_uploader("Reference (old) CSV", type="csv")
cur_f = st.sidebar.file_uploader("Current (new) CSV", type="csv")

if use_demo:
    ref, cur = make_demo()
elif ref_f and cur_f:
    try:
        ref, cur = pd.read_csv(ref_f), pd.read_csv(cur_f)
    except Exception as e:
        st.error(f"Could not read the files: {e}")
        st.stop()
else:
    st.info("Upload two CSVs in the sidebar, or tick 'Use demo data'.")
    st.stop()

st.subheader("Schema changes")
st.json(schema_diff(ref, cur))

rep = build_report(ref, cur)
n_high, n_med = int((rep.severity == "high").sum()), int((rep.severity == "medium").sum())
if n_high:
    st.error(f"{n_high} high-severity and {n_med} medium-severity columns")
elif n_med:
    st.warning(f"{n_med} medium-severity columns")
else:
    st.success("No drift found")

colors = {"high": "background-color:#f8d7da", "medium": "background-color:#fff3cd"}
st.dataframe(rep.style.map(lambda v: colors.get(v, ""), subset=["severity"]))
st.download_button("Download report (CSV)", rep.to_csv(index=False), "drift_report.csv", "text/csv")
st.caption("Thresholds are conventions, not laws. See the README for measured detection and false-alarm rates.")
