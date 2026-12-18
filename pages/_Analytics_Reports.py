# pages/5_Analytics_Reports.py

import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

from utils.styles import CUSTOM_CSS, LOGO, BLUE, GREEN, NAVY, AMBER, PURPLE, MUTED, phead, summary
from utils.charts import style
from utils.data import tier

st.set_page_config(page_title="Analytics & Reports", layout="wide", initial_sidebar_state="expanded")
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
m = b["metrics"]
cm = b["cm"]

# ===================== PAGE CONTENT =====================
st.markdown('<div class="sec">6. Model Performance</div>', unsafe_allow_html=True)

cs = st.columns(4)
for c, (lab, val, sub, color) in zip(cs, [
    ("ROC-AUC", f"{m['ROC-AUC']:.2f}", "ranking quality", BLUE),
    ("Recall", f"{m['Recall']:.2f}", "leavers caught", BLUE),
    ("Precision", f"{m['Precision']:.2f}", "flags correct", BLUE),
    ("F1 Score", f"{m['F1']:.2f}", "balance", BLUE)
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
c1, c2, c3 = st.columns(3)

with c1.container(border=True):
    phead("Confusion matrix", "ph-blue")
    figcm = px.imshow(
        cm, text_auto=True, color_continuous_scale="Blues",
        x=["Pred: Stay", "Pred: Leave"],
        y=["Actual: Stay", "Actual: Leave"]
    )
    figcm.update_layout(
        template="plotly_white", height=290, coloraxis_showscale=False,
        margin=dict(l=10, r=10, t=10, b=10),
        font=dict(family="Helvetica, Arial, sans-serif")
    )
    st.plotly_chart(figcm, use_container_width=True)

with c2.container(border=True):
    phead("ROC curve", "ph-blue")
    fpr, tpr = b["roc"]
    fr = go.Figure()
    fr.add_trace(go.Scatter(x=fpr, y=tpr, line=dict(color=BLUE, width=2.5)))
    fr.add_trace(go.Scatter(x=[0, 1], y=[0, 1], line=dict(color=BLUE, dash="dash")))
    fr.update_layout(xaxis_title="False positive rate", yaxis_title="True positive rate")
    st.plotly_chart(style(fr, 290), use_container_width=True)

with c3.container(border=True):
    phead("Precision–recall", "ph-blue")
    rc, pc = b["pr"]
    fp = go.Figure(go.Scatter(x=rc, y=pc, fill="tozeroy", line=dict(color=BLUE, width=2)))
    fp.update_layout(xaxis_title="Recall", yaxis_title="Precision")
    st.plotly_chart(style(fp, 290), use_container_width=True)

with st.container(border=True):
    phead("At-risk employee list", "ph-blue")
    out = data[data["risk"] >= 0.30].copy()
    out["risk_tier"] = out["risk"].apply(tier)
    out["risk_percent"] = (out["risk"] * 100).round(1)
    cols = [c for c in [
        "JobRole", "Department", "MonthlyIncome", "OverTime",
        "JobSatisfaction", "WorkLifeBalance", "YearsSinceLastPromotion",
        "risk_percent", "risk_tier"
    ] if c in out.columns]
    st.dataframe(out[cols].sort_values("risk_percent", ascending=False), use_container_width=True, height=300)
    st.download_button(
        "Download at-risk list (CSV)",
        out[cols].to_csv(index=False).encode(),
        "at_risk_employees.csv",
        "text/csv"
    )

tn, fp_, fn, tp = cm.ravel()

summary([
    f"ROC-AUC <b>{m['ROC-AUC']:.2f}</b> — ranks a random leaver above a random stayer ~{m['ROC-AUC']*100:.0f}% of the time.",
    f"Caught <b>{tp}</b> of <b>{tp+fn}</b> actual leavers (recall {m['Recall']:.2f}) with <b>{fp_}</b> false alarms.",
    f"Precision <b>{m['Precision']:.2f}</b>: ~{m['Precision']*100:.0f}% of flags were genuine leavers.",
    "Because leavers are rare, recall matters more here than raw accuracy."
])