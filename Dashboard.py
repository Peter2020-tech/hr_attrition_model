# app.py
import streamlit as st
import pandas as pd
from utils.styles import (
    CUSTOM_CSS, LOGO, BLUE, GREEN, RED, AMBER, NAVY, PURPLE, TEAL, MUTED,
    phead, summary, ICON_PEOPLE, ICON_STAR
)
from utils.charts import style, hbar, vbar, sparkline
from utils.data import (
    load_data, clean_report, train_model, predict_one, shap_row,
    tier, rate_by, recs_for, pretty, FORM_NUM, FORM_CAT
)
import plotly.graph_objects as go

st.set_page_config(
    page_title="HR Attrition Dashboard",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# ---------- Sidebar ----------
with st.sidebar:
    st.markdown(
        f"<div style='display:flex;align-items:center;gap:10px;padding:6px 4px 12px'>{LOGO}"
        f"<div><div style='font-weight:800;font-size:1.05rem;color:#fff'>HR Attrition</div>"
        f"<div style='color:#9fb0c8;font-size:.78rem'>Predict · Explain · Support</div></div></div>",
        unsafe_allow_html=True
    )
    up = st.file_uploader("Upload HR dataset (CSV)", type=["csv"])

# ---------- Session State (Load once) ----------
if "df" not in st.session_state:
    st.session_state.df = None
    st.session_state.model_bundle = None
    st.session_state.rep = None

if up is not None:
    df = load_data(up)
    st.session_state.df = df
    st.session_state.rep = clean_report(df)
    st.session_state.model_bundle = train_model(df)
elif st.session_state.df is None:
    try:
        df = pd.read_csv("HR-Employee-Attrition.csv")
        st.session_state.df = df
        st.session_state.rep = clean_report(df)
        st.session_state.model_bundle = train_model(df)
    except Exception:
        pass

df = st.session_state.df
rep = st.session_state.rep
b = st.session_state.model_bundle

# Top bar
conn = "Data connected" if df is not None else "No data"
st.markdown(f"""
<div class="topbar">
    <div class="brand">{LOGO}
        <div>
            <div class="t1">Employee Attrition Prediction &amp; HR Decision Support</div>
            <div class="t2">Predict • Explain • Support</div>
        </div>
    </div>
    <div class="status">
        <span class="conn"><span class="d"></span>{conn}</span>
        <span class="who">HR Manager</span>
    </div>
</div>
""", unsafe_allow_html=True)

if df is None:
    st.markdown("#### Upload your HR dataset (CSV) in the sidebar to begin.")
    st.info(" upload your dataset once, the data will be available all throughout the entire processing.")
    st.stop()

miss = [c for c in FORM_NUM + FORM_CAT + ["Attrition", "Department"] if c not in df.columns]
if miss:
    st.error("Missing required columns: " + ", ".join(miss))
    st.stop()

# Prepare data
data = b["data"]
overall = (df["Attrition"] == "Yes").mean() * 100
at_risk = int((data["risk"] >= 0.30).sum())
total = len(df)
top_factor = b["imp_pct"].index[0]
ten = rate_by(df, "YearsAtCompany")
spark = sparkline(list(ten[ten.index <= 12].values))

# ===================== DASHBOARD =====================
k1, k2, k3, k4 = st.columns(4)
ten = rate_by(df, "YearsAtCompany")
spark = sparkline(list(ten[ten.index <= 12].values))

with k1.container(border=True):
    st.markdown(f'''
    <div class="kpi">
        <div class="label">Overall Attrition Rate</div>
        <div class="row"><div class="value" style="color:{NAVY}">{overall:.1f}%</div>{spark}</div>
        <div class="sub">{rep["n_leavers"]} of {total} employees left</div>
    </div>
    ''', unsafe_allow_html=True)

with k2.container(border=True):
    st.markdown(f'''
    <div class="kpi">
        <div class="label">At-Risk Employees</div>
        <div class="row"><div class="value" style="color:{RED}">{at_risk}</div>{ICON_PEOPLE(RED)}</div>
        <div class="sub">{at_risk/total*100:.1f}% of workforce (risk ≥ 30%)</div>
    </div>
    ''', unsafe_allow_html=True)

with k3.container(border=True):
    st.markdown(f'''
    <div class="kpi">
        <div class="label">Total Employees</div>
        <div class="row"><div class="value" style="color:{BLUE}">{total:,}</div>{ICON_PEOPLE(BLUE)}</div>
        <div class="sub">{rep["clean_cols"]} features after cleaning</div>
    </div>
    ''', unsafe_allow_html=True)

with k4.container(border=True):
    st.markdown(f'''
    <div class="kpi">
        <div class="label">Top Risk Factor</div>
        <div class="row"><div class="value" style="font-size:1.3rem;color:{AMBER}">{pretty(top_factor)}</div>{ICON_STAR(AMBER)}</div>
        <div class="sub">{b["imp_pct"].iloc[0]:.0f}% of model importance</div>
    </div>
    ''', unsafe_allow_html=True)

st.write("")
c1, c2, c3 = st.columns([1.05, 1.0, 1.45])

with c1.container(border=True):
    phead("1. Attrition Prediction", "ph-blue")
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
    "Age": age, "MonthlyIncome": income, "YearsAtCompany": yac,
    "JobSatisfaction": js, "WorkLifeBalance": wlb,
    "YearsSinceLastPromotion": yslp, "JobRole": role, "OverTime": ot
}
prob, row = predict_one(b, emp)
t = tier(prob)
col = {"High": RED, "Medium": AMBER, "Low": GREEN}[t]
contrib = shap_row(b, row)
topc = sorted(contrib.items(), key=lambda kv: abs(kv[1]), reverse=True)[:5]

with c2.container(border=True):
    phead("Prediction Result", "ph-blue")
    st.markdown(f'<div class="badge" style="background:{col}14;color:{col};border:1px solid {col}">{t} Risk of Attrition</div>', unsafe_allow_html=True)
    st.markdown(f'''
    <div style="margin:12px 0 2px;color:{MUTED};font-weight:600">Predicted Probability</div>
    <div style="font-size:2.6rem;font-weight:800;color:{col};line-height:1">{prob*100:.0f}%</div>
    ''', unsafe_allow_html=True)
    st.progress(min(int(prob * 100), 100))
    st.markdown(f'<div style="margin-top:10px;color:#33404e"><b>Model Used:</b> Random Forest</div>', unsafe_allow_html=True)

with c3.container(border=True):
    phead("2. Explainable AI (SHAP)", "ph-blue")
    tv = topc[::-1]
    fig = go.Figure(go.Bar(
        x=[v for _, v in tv],
        y=[pretty(k) for k, _ in tv],
        orientation="h",
        marker_color=[RED if v > 0 else BLUE for _, v in tv],
        text=[f"{v:+.2f}" for _, v in tv],
        textposition="outside",
        cliponaxis=False
    ))
    fig.update_layout(xaxis_title="← lowers risk     raises risk →", yaxis_title="")
    st.plotly_chart(style(fig, 250, "Key factors influencing the prediction"), use_container_width=True)
    pos = [pretty(k) for k, v in sorted(contrib.items(), key=lambda kv: kv[1], reverse=True) if v > 0][:3]
    st.markdown(f'''
    <div class="why"><b>Why?</b> This employee is more likely to leave because of: 
    {", ".join(pos) if pos else "no strong risk factors"}.</div>
    ''', unsafe_allow_html=True)

c4, c5 = st.columns([1, 1.25])

with c4.container(border=True):
    phead("3. HR Decision Support", "ph-green")
    st.markdown("**Recommended Actions**")
    for r in recs_for(emp):
        st.markdown(f"- {r}")
    st.markdown('<div class="note">These are recommendations for HR consideration, not automated decisions.</div>', unsafe_allow_html=True)

with c5.container(border=True):
    phead("4. Workforce Analytics", "ph-navy")
    a1, a2 = st.columns(2)
    with a1:
        tn = ten[ten.index <= 15]
        f1 = go.Figure(go.Scatter(x=tn.index, y=tn.values, mode="lines+markers",
                                  line=dict(color=BLUE, width=2.5), marker=dict(size=5)))
        f1.update_layout(xaxis_title="Years at company", yaxis_title="% left")
        st.plotly_chart(style(f1, 250, "Attrition by tenure"), use_container_width=True)
    with a2:
        imp = b["imp_pct"].head(5)
        imp.index = [pretty(i) for i in imp.index]
        st.plotly_chart(hbar(imp, "Top risk factors", xlab="% importance", color=PURPLE, height=250), use_container_width=True)

st.write("")
st.markdown('<div class="sec" style="border-radius:6px">Workforce overview</div>', unsafe_allow_html=True)
g1, g2, g3 = st.columns(3)
g1.plotly_chart(hbar(rate_by(df, "Department"), "Attrition by department", height=300), use_container_width=True)
g2.plotly_chart(hbar(rate_by(df, "JobRole"), "Attrition by job role", height=330), use_container_width=True)
g3.plotly_chart(vbar(rate_by(df, "OverTime"), "Attrition by overtime", color=TEAL, height=300), use_container_width=True)

dep = rate_by(df, "Department")
rolr = rate_by(df, "JobRole")
otr = rate_by(df, "OverTime")

summary([
    f"Overall attrition is <b>{overall:.1f}%</b> ({rep['n_leavers']} of {total}); the model flags <b>{at_risk}</b> employees at risk.",
    f"The sample employee shown is <b>{t.lower()} risk</b> at <b>{prob*100:.0f}%</b>, driven mainly by {', '.join(pos) if pos else 'no strong factors'}.",
    f"Across the workforce, attrition is highest in <b>{dep.idxmax()}</b> ({dep.max():.1f}%) and the <b>{rolr.idxmax()}</b> role; overtime raises it to <b>{otr.get('Yes',0):.1f}%</b> vs <b>{otr.get('No',0):.1f}%</b>.",
    "Adjust the form on the left to score any employee live — the result, SHAP factors and recommendations update instantly.",
])
