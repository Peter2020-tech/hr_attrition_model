# pages/7_ℹ️_About.py

import streamlit as st

from utils.styles import CUSTOM_CSS, LOGO, summary
from utils.data import load_data, train_model, FORM_NUM, FORM_CAT

st.set_page_config(page_title="About", layout="wide", initial_sidebar_state="expanded")
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.markdown(
        f"<div style='display:flex;align-items:center;gap:10px;padding:6px 4px 12px'>{LOGO}"
        f"<div><div style='font-weight:800;font-size:1.05rem;color:#fff'>HR Attrition</div>"
        f"<div style='color:#9fb0c8;font-size:.78rem'>Predict · Explain · Support</div></div></div>",
        unsafe_allow_html=True
    )
    up = st.file_uploader("Upload HR dataset (CSV)", type=["csv"], key="about_upload")

# Load data (optional, just for metrics)
df = None
if up is not None:
    df = load_data(up)
else:
    try:
        import pandas as pd
        df = pd.read_csv("HR-Employee-Attrition.csv")
    except Exception:
        df = None

m = {"ROC-AUC": 0.0, "Recall": 0.0, "Precision": 0.0, "F1": 0.0}
if df is not None:
    miss = [c for c in FORM_NUM + FORM_CAT + ["Attrition"] if c not in df.columns]
    if not miss:
        b = train_model(df)
        m = b["metrics"]

# ===================== PAGE CONTENT =====================
st.markdown('<div class="sec">About this system</div>', unsafe_allow_html=True)

st.markdown(f"""
This dashboard takes an HR dataset from **raw file to retention action**:

1. **Data Cleaning** — missing values, duplicates, constant/ID columns, encoding.
2. **Data Exploration** — who leaves and why, before modelling.
3. **Attrition Prediction** — a **Random Forest** scores each employee (High / Medium / Low).
4. **Explainable AI (SHAP)** — the factors behind each prediction.
5. **HR Decision Support** — risk turned into changeable actions.
6. **Analytics & Reports** — performance and a downloadable at-risk list.

**Performance (test data):**  
ROC-AUC **{m['ROC-AUC']:.2f}** · Recall **{m['Recall']:.2f}** · Precision **{m['Precision']:.2f}** · F1 **{m['F1']:.2f}**
""")

summary([
    "A full pipeline: cleaning, exploration, prediction, explanation, HR action.",
    "Every prediction is explainable, so HR sees the reasons behind a score.",
    "Decision support, not an automatic decision-maker — the final call rests with a person."
], title="In short")