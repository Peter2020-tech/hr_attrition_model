# pages/3_Explainable_AI.py

import streamlit as st
import pandas as pd
import numpy as np

from utils.styles import CUSTOM_CSS, LOGO, phead, summary
from utils.charts import hbar
from utils.data import pretty

try:
    import shap
    HAS_SHAP = True
except Exception:
    HAS_SHAP = False

st.set_page_config(page_title="Explainable AI", layout="wide", initial_sidebar_state="expanded")
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# ---------- Sidebar ----------
with st.sidebar:
    st.markdown(
        f"<div style='display:flex;align-items:center;gap:10px;padding:6px 4px 12px'>{LOGO}"
        f"<div><div style='font-weight:800;font-size:1.05rem;color:#fff'>HR Attrition</div>"
        f"<div style='color:#9fb0c8;font-size:.78rem'>Predict · Explain · Support</div></div></div>",
        unsafe_allow_html=True
    )

# ---------- Get data from session state ----------
df = st.session_state.get("df")
b = st.session_state.get("model_bundle")

if df is None or b is None:
    st.warning("Please upload the HR dataset on the **Dashboard** page first.")
    st.info("Go back to the Dashboard, upload the CSV once, then come back to this page.")
    st.stop()

# ===================== PAGE CONTENT =====================
st.markdown('<div class="sec">4. Explainable AI (SHAP)</div>', unsafe_allow_html=True)

if HAS_SHAP and b.get("explainer") is not None:
    sample = b["X"].sample(min(300, len(b["X"])), random_state=42)
    sv = np.array(b["explainer"].shap_values(sample))
    sv = sv[:, :, 1] if sv.ndim == 3 else (np.array(sv[1]) if isinstance(sv, list) else sv)
    ma = pd.Series(np.abs(sv).mean(0), index=b["features"]).sort_values().tail(12)
    ma.index = [pretty(i) for i in ma.index]
    st.plotly_chart(hbar(ma, xlab="average |SHAP| impact", pct=False), use_container_width=True)
    drv = ma.sort_values(ascending=False).head(3).index.tolist()
else:
    imp = b["imp_pct"].head(12).copy()
    imp.index = [pretty(i) for i in imp.index]
    st.plotly_chart(hbar(imp, xlab="% importance"), use_container_width=True)
    drv = imp.sort_values(ascending=False).head(3).index.tolist()

st.markdown(
    '<div class="note">SHAP shows how much, and in which direction, each factor pushes an employee\'s risk — making the model transparent.</div>',
    unsafe_allow_html=True
)

summary([
    f"The strongest overall drivers are <b>{', '.join(drv)}</b>.",
    "Most top drivers are changeable, which makes the model actionable.",
    "Per-employee explanations appear on the Prediction page."
])