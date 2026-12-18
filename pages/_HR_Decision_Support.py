# pages/4_HR_Decision_Support.py

import streamlit as st

from utils.styles import CUSTOM_CSS, LOGO, RED, AMBER, NAVY, phead, summary
from utils.data import tier

st.set_page_config(page_title="HR Decision Support", layout="wide", initial_sidebar_state="expanded")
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

data = b["data"]
total = len(df)

# ===================== PAGE CONTENT =====================
st.markdown('<div class="sec">5. HR Decision Support</div>', unsafe_allow_html=True)

flagged = data[data["risk"] >= 0.30].sort_values("risk", ascending=False)
n_high = int((data["risk"] >= 0.60).sum())
n_med = len(flagged) - n_high

cs = st.columns(3)
for c, (lab, val, sub, color) in zip(cs, [
    ("High risk (≥60%)", n_high, "act first", RED),
    ("Medium risk (30–60%)", n_med, "monitor & engage", AMBER),
    ("Total flagged", len(flagged), f"{len(flagged)/total*100:.1f}% of workforce", NAVY)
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

with st.container(border=True):
    phead("Priority employees and suggested actions", "ph-green")
    for _, e in flagged.head(15).iterrows():
        t = tier(e["risk"])
        color = {"High": RED, "Medium": AMBER}.get(t, NAVY)
        acts = []
        if e.get("OverTime") == "Yes":
            acts.append("review overtime")
        if e.get("JobSatisfaction", 3) <= 2:
            acts.append("engagement chat")
        if e.get("WorkLifeBalance", 3) <= 2:
            acts.append("work-life review")
        if e.get("YearsSinceLastPromotion", 0) >= 4:
            acts.append("career development")
        if not acts:
            acts = ["monitor"]
        st.markdown(
            f'<span class="pill" style="background:{color}18;color:{color}">{t}</span> '
            f'{e.get("JobRole", "")} · ${int(e.get("MonthlyIncome", 0)):,} · risk {e["risk"]*100:.0f}%  →  {"; ".join(acts)}',
            unsafe_allow_html=True
        )

summary([
    f"<b>{len(flagged)}</b> flagged at ≥30% risk: <b>{n_high}</b> high, <b>{n_med}</b> medium.",
    "High-risk staff are the first priority for a retention conversation.",
    "Suggested actions target changeable factors only.",
    "Recommendations for HR consideration, not automated decisions."
])