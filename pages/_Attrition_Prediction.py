# pages/2_Attrition_Prediction.py

import streamlit as st
import plotly.graph_objects as go

from utils.styles import (
    CUSTOM_CSS, LOGO, BLUE, GREEN, RED, AMBER, MUTED, phead, summary
)
from utils.charts import style
from utils.data import predict_one, shap_row, tier, recs_for, pretty

st.set_page_config(page_title="Attrition Prediction", layout="wide", initial_sidebar_state="expanded")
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
    st.info("Go back to the Dashboard (app), upload the CSV once, then come back to this page.")
    st.stop()

# ===================== PAGE CONTENT =====================
st.markdown('<div class="sec">3. Attrition Prediction</div>', unsafe_allow_html=True)

c1, c2 = st.columns([1, 1.1])

with c1.container(border=True):
    phead("Enter employee details", "ph-blue")
    age = st.number_input("Age", 18, 65, 32)
    roles = sorted(df["JobRole"].unique().tolist())
    role = st.selectbox("Job Role", roles, roles.index("Sales Executive") if "Sales Executive" in roles else 0)
    income = st.number_input("Monthly Income ($)", 1000, 20000, 5200, step=100)
    yac = st.number_input("Years at Company", 0, 40, 3)
    js = st.select_slider("Job Satisfaction (1-4)", [1, 2, 3, 4], 2)
    wlb = st.select_slider("Work-Life Balance (1-4)", [1, 2, 3, 4], 2)
    ot = st.selectbox("Overtime", ["Yes", "No"], 0)
    yslp = st.number_input("Years Since Last Promotion", 0, 20, 1)
    st.button("Predict Attrition Risk", use_container_width=True)

emp = {
    "Age": age,
    "MonthlyIncome": income,
    "YearsAtCompany": yac,
    "JobSatisfaction": js,
    "WorkLifeBalance": wlb,
    "YearsSinceLastPromotion": yslp,
    "JobRole": role,
    "OverTime": ot
}

prob, row = predict_one(b, emp)
t = tier(prob)
col = {"High": RED, "Medium": AMBER, "Low": BLUE}[t]
contrib = shap_row(b, row)
topc = sorted(contrib.items(), key=lambda kv: abs(kv[1]), reverse=True)[:6][::-1]

with c2.container(border=True):
    phead("Prediction result", "ph-blue")
    st.markdown(
        f'<div class="badge" style="background:{col}14;color:{col};border:1px solid {col}">{t} Risk of Attrition</div>',
        unsafe_allow_html=True
    )
    st.markdown(
        f'### Predicted Probability: <span style="color:{col}">{prob*100:.0f}%</span>',
        unsafe_allow_html=True
    )
    st.progress(min(int(prob * 100), 100))
    st.caption("Model: Random Forest  ·  Risk tier: " + t)

    fig = go.Figure(go.Bar(
        x=[v for _, v in topc],
        y=[pretty(k) for k, _ in topc],
        orientation="h",
        marker_color=[RED if v > 0 else BLUE for _, v in topc],
        text=[f"{v:+.2f}" for _, v in topc],
        textposition="outside",
        cliponaxis=False
    ))
    fig.update_layout(xaxis_title="← lowers risk     raises risk →", yaxis_title="")
    st.plotly_chart(style(fig, 300, "Why? Key factors"), use_container_width=True)

with st.container(border=True):
    phead("Recommended HR actions", "ph-blue")
    for r in recs_for(emp):
        st.markdown(f"- {r}")
    st.markdown(
        '<div class="note">Recommendations for HR consideration, not automated decisions.</div>',
        unsafe_allow_html=True
    )

pos = [pretty(k) for k, v in sorted(contrib.items(), key=lambda kv: kv[1], reverse=True) if v > 0][:3]

summary([
    f"This employee is <b>{t} risk</b> at <b>{prob*100:.0f}%</b>.",
    f"Main risk-raising factors: <b>{', '.join(pos) if pos else 'none strong'}</b>.",
    "Recommended actions target the changeable factors behind the risk.",
    "A decision-support estimate — use it to start a conversation, not to act automatically."
])