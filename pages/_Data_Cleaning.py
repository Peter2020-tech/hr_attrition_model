# pages/1_Data_Cleaning.py

import streamlit as st
import plotly.graph_objects as go

from utils.styles import CUSTOM_CSS, LOGO, BLUE, GREEN, RED, NAVY, PURPLE, phead, summary
from utils.charts import style

st.set_page_config(page_title="Data Cleaning", layout="wide", initial_sidebar_state="expanded")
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
rep = st.session_state.get("rep")

if df is None or rep is None:
    st.warning("Please upload the HR dataset on the **Dashboard** page first.")
    st.info("Go back to the Dashboard, upload the CSV once, then come back to this page.")
    st.stop()

# ===================== PAGE CONTENT =====================
st.markdown('<div class="sec">1. Data Cleaning — preparing the raw data</div>', unsafe_allow_html=True)
st.write("Before any modelling, the raw dataset is checked and tidied. Each step is shown on your actual data.")

cols = st.columns(4)
for c, (lab, val, sub, color) in zip(cols, [
    ("Raw Rows", f"{rep['rows']:,}", "employee records", BLUE),
    ("Raw Columns", f"{rep['cols']}", "fields in the file", BLUE),
    ("Missing Values", f"{rep['missing']}", "empty cells", GREEN if rep['missing'] == 0 else RED),
    ("Duplicate Rows", f"{rep['dupes']}", "repeated records", GREEN if rep['dupes'] == 0 else RED)
]):
    with c.container(border=True):
        st.markdown(f'''
        <div class="kpi">
            <div class="label">{lab}</div>
            <div class="value" style="color:{color}">{val}</div>
            <div class="sub">{sub}</div>
        </div>
        ''', unsafe_allow_html=True)

st.write("")

if rep["missing"] == 0 and rep["dupes"] == 0:
    st.markdown(
        '<div class="good">The data is clean: no missing values and no duplicate rows.</div>',
        unsafe_allow_html=True
    )

l, r = st.columns(2)

with l.container(border=True):
    phead("Columns removed", "ph-navy")
    st.write("**Constant columns** (same value for everyone):")
    for c in rep["const_cols"]:
        st.markdown(f"- `{c}` — value `{df[c].iloc[0]}` for all rows")
    if rep["id_col"]:
        st.markdown(f"**Identifier column:** `{rep['id_col']}` — {df[rep['id_col']].nunique():,} unique IDs")
    st.markdown(
        f'<div class="note">Removed <b>{len(rep["dropped"])}</b> columns; features go from <b>{rep["cols"]}</b> to <b>{rep["clean_cols"]}</b>.</div>',
        unsafe_allow_html=True
    )

with r.container(border=True):
    phead("Target balance (Attrition)", "ph-purple")
    figp = go.Figure(go.Pie(
        values=[rep["n_stayers"], rep["n_leavers"]],
        labels=["Stayed (No)", "Left (Yes)"],
        hole=0.5,
        marker_colors=[BLUE, RED],
        sort=False,
        textinfo="label+percent"
    ))
    st.plotly_chart(style(figp, 300), use_container_width=True)

imbalance = rep["n_stayers"] / max(rep["n_leavers"], 1)

summary([
    f"<b>{rep['rows']:,}</b> records retained — <b>{rep['missing']}</b> missing, <b>{rep['dupes']}</b> duplicates.",
    f"<b>{len(rep['dropped'])}</b> uninformative columns removed, leaving <b>{rep['clean_cols']}</b> features.",
    f"Imbalanced data: only <b>{rep['n_leavers']/rep['rows']*100:.1f}%</b> left (~{imbalance:.1f} stayers per leaver).",
    "After encoding, the data is ready for modelling.",
])