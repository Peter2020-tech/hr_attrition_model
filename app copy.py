# ============================================================================
#  Employee Attrition Prediction & HR Decision Support System
#  Dashboard styled to match the design mockup, with a working model underneath.
#  Run:   py -m streamlit run app.py      (or:  streamlit run app.py)
# ============================================================================

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (roc_auc_score, recall_score, precision_score,
                             f1_score, confusion_matrix, roc_curve, precision_recall_curve)
try:
    from streamlit_option_menu import option_menu
    HAS_MENU = True
except Exception:
    HAS_MENU = False
try:
    import shap
    HAS_SHAP = True
except Exception:
    HAS_SHAP = False

st.set_page_config(page_title="HR Attrition Dashboard", layout="wide",
                   initial_sidebar_state="expanded")

# ---- palette (matches the mockup) ------------------------------------------
INK="#16263a"; NAVY="#1f3a5f"; BLUE="#2d6cdf"; GREEN="#2e9b63"; PURPLE="#6a3fb0"
RED="#e23b3b"; AMBER="#e08a1e"; TEAL="#2a8c82"; MUTED="#6a7482"; GRID="#eef1f5"
SIDEBG="#16233f"; FONT="Helvetica, Arial, sans-serif"

LOGO = """<svg width="54" height="54" viewBox="0 0 54 54" xmlns="http://www.w3.org/2000/svg">
<circle cx="17" cy="15" r="7" fill="#2d6cdf"/><circle cx="29" cy="17" r="6" fill="#2a8c82"/>
<path d="M6 40c0-7 5-11 11-11s11 4 11 11v3H6z" fill="#2d6cdf"/>
<path d="M20 42c0-6 4-10 9-10s9 4 9 10v2H20z" fill="#2a8c82"/>
<path d="M34 44V30h5v14zM41 44V24h5v20zM48 44V18h5v26z" fill="#2e9b63"/>
<path d="M34 30l6-6 4 3 8-9" stroke="#2e9b63" stroke-width="2.4" fill="none" stroke-linecap="round"/>
</svg>"""

st.markdown(f"""
<style>
.block-container {{padding-top:1rem; padding-bottom:2rem; max-width:1500px;}}
html, body, [class*="css"] {{font-family:{FONT};}}
#MainMenu, footer, [data-testid="stToolbar"] {{visibility:hidden;}}
header[data-testid="stHeader"] {{background:transparent;}}
/* keep the control that re-opens the sidebar always visible and clickable */
[data-testid="stExpandSidebarButton"] {{visibility:visible !important; opacity:1 !important;}}
[data-testid="stExpandSidebarButton"] button {{visibility:visible !important; opacity:1 !important;
    background:#eef1f6; border:1px solid #d9dee7; color:{NAVY}; box-shadow:0 1px 3px rgba(0,0,0,.12);}}

/* dark sidebar like the mockup */
section[data-testid="stSidebar"] {{background:{SIDEBG};}}
section[data-testid="stSidebar"] * {{color:#e6ecf5;}}
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] {{background:#223457; border:1px dashed #44608c;}}
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] * {{color:#dfe6f0 !important;}}
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button {{background:#2d6cdf; color:#fff; border:none;}}

/* top bar */
.topbar {{display:flex; align-items:center; justify-content:space-between; gap:16px; margin-bottom:12px;}}
.brand {{display:flex; align-items:center; gap:14px;}}
.brand .t1 {{font-size:1.5rem; font-weight:800; color:{INK}; line-height:1.15;}}
.brand .t2 {{color:{MUTED}; font-size:.95rem; font-weight:600; letter-spacing:.5px;}}
.status {{display:flex; align-items:center; gap:18px;}}
.conn {{color:#2e9b63; font-weight:600; font-size:.9rem;}}
.conn .d {{height:9px;width:9px;border-radius:50%;background:#2e9b63;display:inline-block;margin-right:6px;}}
.who {{background:#eef1f6;border:1px solid #e0e5ec;border-radius:22px;padding:7px 16px;font-weight:600;color:#33404e;font-size:.9rem;}}

/* panel headers (flush inside bordered containers) */
.ph {{margin:-16px -16px 14px -16px; padding:10px 16px; color:#fff; font-weight:700;
      font-size:1.0rem; border-radius:8px 8px 0 0;}}
.ph-blue{{background:{BLUE}}} .ph-green{{background:{GREEN}}} .ph-purple{{background:{PURPLE}}}
.ph-navy{{background:{NAVY}}} .ph-teal{{background:{TEAL}}}

/* kpi */
.kpi .label {{color:{MUTED}; font-size:.78rem; font-weight:700; text-transform:uppercase; letter-spacing:.5px;}}
.kpi .value {{font-size:2.0rem; font-weight:800; line-height:1.15;}}
.kpi .sub {{color:#9aa5b1; font-size:.78rem;}}
.kpi .row {{display:flex; align-items:center; justify-content:space-between;}}

.badge {{display:inline-block; padding:12px 18px; border-radius:9px; font-weight:800; font-size:1.25rem; width:100%; text-align:center;}}
.why {{background:#eef4fb; border:1px solid #d6e4f3; border-radius:8px; padding:12px 14px; color:#234a73; font-size:.86rem;}}
.note {{background:#eef4fb; border:1px solid #d6e4f3; border-radius:6px; padding:9px 12px; color:#234a73; font-size:.84rem;}}
.good {{background:#eef7f1; border:1px solid #cfe8d9; border-radius:6px; padding:10px 13px; color:#1f6a44; font-size:.88rem;}}
.pill {{display:inline-block; padding:3px 11px; border-radius:4px; font-size:.78rem; font-weight:700;}}
.summary {{background:#f6f8fa; border:1px solid #e4e7ec; border-left:4px solid {NAVY}; border-radius:6px; padding:14px 20px; margin-top:16px;}}
.summary h4 {{margin:0 0 8px 0; color:{NAVY}; font-size:.82rem; letter-spacing:.7px; text-transform:uppercase;}}
.summary ul {{margin:0; padding-left:18px;}} .summary li {{margin:5px 0; color:#2f3a46; font-size:.92rem; line-height:1.55;}}
.sec {{background:{NAVY}; color:#fff; padding:10px 16px; font-weight:600; font-size:1rem; border-radius:6px 6px 0 0; margin-top:10px;}}
div[data-testid="stVerticalBlockBorderWrapper"] {{box-shadow:0 1px 3px rgba(16,40,70,.05);}}
.stButton button {{background:{BLUE}; color:#fff; border:none; font-weight:700;}}
.stButton button:hover {{background:#2459b8; color:#fff;}}
</style>
""", unsafe_allow_html=True)

def phead(text, cls):
    st.markdown(f'<div class="ph {cls}">{text}</div>', unsafe_allow_html=True)
def summary(points, title="Summary — key takeaways"):
    st.markdown(f'<div class="summary"><h4>{title}</h4><ul>'
                + "".join(f"<li>{p}</li>" for p in points) + "</ul></div>", unsafe_allow_html=True)

def ICON_PEOPLE(c): return (f'<svg width="40" height="40" viewBox="0 0 40 40"><circle cx="13" cy="13" r="6" fill="{c}"/>'
    f'<circle cx="26" cy="15" r="5" fill="{c}"/><path d="M3 34c0-6 4-9 10-9s10 3 10 9z" fill="{c}"/>'
    f'<path d="M20 34c0-5 3-8 8-8s9 3 9 8z" fill="{c}" opacity=".75"/></svg>')
def ICON_STAR(c): return (f'<svg width="38" height="38" viewBox="0 0 38 38"><path d="M19 3l5 10 11 1-8 7 2 11-10-6-10 6 2-11-8-7 11-1z" fill="{c}"/></svg>')
def sparkline(vals, w=150, h=38, color=BLUE):
    if len(vals) < 2: return ""
    lo, hi = min(vals), max(vals); rng = (hi - lo) or 1
    pts = " ".join(f"{i/(len(vals)-1)*w:.1f},{h-6-(v-lo)/rng*(h-12):.1f}" for i, v in enumerate(vals))
    last = pts.split()[-1]
    return (f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}"><polyline points="{pts}" fill="none" '
            f'stroke="{color}" stroke-width="2"/><circle cx="{last.split(",")[0]}" cy="{last.split(",")[1]}" r="3" fill="{color}"/></svg>')

# ---- chart helpers ----------------------------------------------------------
def style(fig, height=320, title=None):
    fig.update_layout(template="plotly_white", height=height,
                      font=dict(family=FONT, size=12, color="#33404e"),
                      title=dict(text=title, font=dict(size=14, color=INK)) if title else None,
                      margin=dict(l=10, r=30, t=44 if title else 14, b=10),
                      coloraxis_showscale=False, showlegend=False)
    fig.update_xaxes(gridcolor=GRID, zeroline=False); fig.update_yaxes(gridcolor=GRID, zeroline=False)
    return fig
def hbar(series, title=None, xlab="% who left", color=BLUE, highlight=True, pct=True, height=None):
    s = series.sort_values(); mx = s.max()
    colors = [NAVY if (highlight and v == mx) else color for v in s.values]
    txt = [f"{v:.1f}%" if pct else f"{v:,.0f}" for v in s.values]
    fig = go.Figure(go.Bar(x=s.values, y=[str(i) for i in s.index], orientation="h", marker_color=colors,
                           text=txt, textposition="outside", cliponaxis=False, textfont=dict(size=11)))
    fig.update_layout(xaxis_title=xlab, yaxis_title="")
    return style(fig, height or max(240, 42*len(s)), title)
def vbar(series, title=None, ylab="% who left", color=BLUE, highlight=True, pct=True, height=320):
    s = series; mx = s.max()
    colors = [BLUE if (highlight and v == mx) else color for v in s.values]
    txt = [f"{v:.1f}%" if pct else f"{v:,.0f}" for v in s.values]
    fig = go.Figure(go.Bar(x=[str(i) for i in s.index], y=s.values, marker_color=colors,
                           text=txt, textposition="outside", cliponaxis=False, textfont=dict(size=11)))
    fig.update_layout(xaxis_title="", yaxis_title=ylab)
    return style(fig, height, title)

ID_COL="EmployeeNumber"
FORM_NUM=["Age","MonthlyIncome","YearsAtCompany","JobSatisfaction","WorkLifeBalance","YearsSinceLastPromotion"]
FORM_CAT=["JobRole","OverTime"]
PRETTY={"MonthlyIncome":"Monthly Income","YearsAtCompany":"Years at Company","JobSatisfaction":"Job Satisfaction",
        "WorkLifeBalance":"Work-Life Balance","YearsSinceLastPromotion":"Years Since Promotion","OverTime":"Overtime"}
def pretty(n):
    if n.startswith("JobRole_"): return "Role: " + n.replace("JobRole_", "")
    if n == "OverTime_Yes": return "Overtime"
    return PRETTY.get(n, n)

# ---- data + model -----------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_data(f): return pd.read_csv(f)
@st.cache_data(show_spinner=False)
def clean_report(df):
    const=[c for c in df.columns if df[c].nunique(dropna=False)<=1]
    drop=const+([ID_COL] if ID_COL in df.columns else [])
    return {"rows":len(df),"cols":df.shape[1],"missing":int(df.isna().sum().sum()),"dupes":int(df.duplicated().sum()),
            "const_cols":const,"id_col":ID_COL if ID_COL in df.columns else None,
            "n_leavers":int((df["Attrition"]=="Yes").sum()),"n_stayers":int((df["Attrition"]=="No").sum()),
            "dropped":drop,"clean_cols":df.shape[1]-len(drop)}
@st.cache_resource(show_spinner=True)
def train_model(df):
    data=df.copy(); data["target"]=(data["Attrition"]=="Yes").astype(int)
    X=pd.get_dummies(data[FORM_NUM+FORM_CAT],columns=FORM_CAT,drop_first=True); feat=list(X.columns); y=data["target"]
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,stratify=y,random_state=42)
    model=RandomForestClassifier(n_estimators=300,max_depth=16,min_samples_leaf=1,class_weight="balanced",random_state=42,n_jobs=-1)
    model.fit(Xtr,ytr); proba=model.predict_proba(Xte)[:,1]; pred=(proba>=.5).astype(int)
    metrics={"ROC-AUC":roc_auc_score(yte,proba),"Recall":recall_score(yte,pred),
             "Precision":precision_score(yte,pred,zero_division=0),"F1":f1_score(yte,pred,zero_division=0)}
    cm=confusion_matrix(yte,pred); fpr,tpr,_=roc_curve(yte,proba); pr_p,pr_r,_=precision_recall_curve(yte,proba)
    model.fit(X,y); data["risk"]=model.predict_proba(X)[:,1]
    imp=pd.Series(model.feature_importances_,index=feat).sort_values(ascending=False); imp_pct=(imp/imp.sum()*100).round(1)
    explainer=None
    if HAS_SHAP:
        try: explainer=shap.TreeExplainer(model)
        except Exception: explainer=None
    return {"model":model,"features":feat,"X":X,"data":data,"metrics":metrics,"imp_pct":imp_pct,
            "explainer":explainer,"cm":cm,"roc":(fpr,tpr),"pr":(pr_r,pr_p)}
def shap_row(b,row):
    if b["explainer"] is not None:
        try:
            sv=np.array(b["explainer"].shap_values(row))
            vals=sv[0,:,1] if sv.ndim==3 else (np.array(sv[1])[0] if isinstance(sv,list) else sv[0])
            return dict(zip(b["features"],np.ravel(vals)))
        except Exception: pass
    base=b["X"].mean()
    return {f:b["model"].feature_importances_[b["features"].index(f)]*np.sign(float(row[f].iloc[0])-float(base[f])) for f in b["features"]}
def predict_one(b, emp):
    row=pd.get_dummies(pd.DataFrame([emp]),columns=FORM_CAT).reindex(columns=b["features"],fill_value=0)
    return float(b["model"].predict_proba(row)[:,1][0]), row
def tier(p): return "High" if p>=.60 else ("Medium" if p>=.30 else "Low")
def rate_by(df,col): return (df.assign(f=(df["Attrition"]=="Yes").astype(int)).groupby(col)["f"].mean().mul(100).round(1))
def recs_for(emp):
    r=[]
    if emp["OverTime"]=="Yes": r.append("Review workload and consider reducing overtime.")
    if emp["YearsSinceLastPromotion"]>=4: r.append("Discuss career development opportunities.")
    if emp["JobSatisfaction"]<=2: r.append("Conduct an employee engagement survey.")
    if emp["WorkLifeBalance"]<=2: r.append("Review work-life balance arrangements.")
    if not r: r.append("Maintain normal engagement; no major changeable risks.")
    return r

# ============================================================================
# SIDEBAR NAV
# ============================================================================
PAGES=["Dashboard","Data Cleaning","Data Exploration","Attrition Prediction",
       "Explainable AI","HR Decision Support","Analytics & Reports","About"]
ICONS=["speedometer2","funnel","search","bullseye","diagram-3","lightbulb","bar-chart","info-circle"]
with st.sidebar:
    st.markdown(f"<div style='display:flex;align-items:center;gap:10px;padding:6px 4px 12px'>{LOGO}"
                f"<div><div style='font-weight:800;font-size:1.05rem;color:#fff'>HR Attrition</div>"
                f"<div style='color:#9fb0c8;font-size:.78rem'>Predict · Explain · Support</div></div></div>", unsafe_allow_html=True)
    up=st.file_uploader("Upload HR dataset (CSV)", type=["csv"])
    if HAS_MENU:
        page=option_menu(None, PAGES, icons=ICONS, default_index=0,
            styles={"container":{"background-color":SIDEBG,"padding":"4px"},
                    "icon":{"color":"#aebfd6","font-size":"15px"},
                    "nav-link":{"color":"#dfe6f0","font-size":"14px","margin":"2px 0","--hover-color":"#223457"},
                    "nav-link-selected":{"background-color":BLUE,"color":"#fff"}})
    else:
        page=st.radio("Navigation", PAGES, label_visibility="collapsed")

df=None
if up is not None: df=load_data(up)
else:
    try: df=pd.read_csv("HR-Employee-Attrition.csv")
    except Exception: df=None

# top bar (shown on every page)
conn = "Data connected" if up is not None else "Sample data"
st   .markdown(f"""<div class="topbar"><div class="brand">{LOGO}
<div><div class="t1">Employee Attrition Prediction &amp; HR Decision Support</div>
<div class="t2">Predict • Explain • Support</div></div></div>
<div class="status"><span class="conn"><span class="d"></span>{conn}</span>
<span class="who">HR Manager ▾</span></div></div>""", unsafe_allow_html=True)

if df is None:
    st.markdown("#### Upload your HR dataset (CSV) in the sidebar to begin.")
    st.info("Use the IBM HR Analytics Employee Attrition file. Every page then fills in automatically.")
    st.stop()
miss=[c for c in FORM_NUM+FORM_CAT+["Attrition","Department"] if c not in df.columns]
if miss: st.error("Missing required columns: "+", ".join(miss)); st.stop()

rep=clean_report(df); b=train_model(df); data=b["data"]
overall=(df["Attrition"]=="Yes").mean()*100
at_risk=int((data["risk"]>=.30).sum()); total=len(df)
top_factor=b["imp_pct"].index[0]

# ============================================================================
# DASHBOARD  (mockup replica — all panels on one screen)
# ============================================================================
if page=="Dashboard":
    # KPI row
    k1,k2,k3,k4=st.columns(4)
    ten=rate_by(df,"YearsAtCompany"); spark=sparkline(list(ten[ten.index<=12].values))
    with k1.container(border=True):
        st.markdown(f'<div class="kpi"><div class="label">Overall Attrition Rate</div>'
                    f'<div class="row"><div class="value" style="color:{NAVY}">{overall:.1f}%</div>{spark}</div>'
                    f'<div class="sub">{rep["n_leavers"]} of {total} employees left</div></div>', unsafe_allow_html=True)
    with k2.container(border=True):
        st.markdown(f'<div class="kpi"><div class="label">At-Risk Employees</div>'
                    f'<div class="row"><div class="value" style="color:{RED}">{at_risk}</div>{ICON_PEOPLE(RED)}</div>'
                    f'<div class="sub">{at_risk/total*100:.1f}% of workforce (risk ≥ 30%)</div></div>', unsafe_allow_html=True)
    with k3.container(border=True):
        st.markdown(f'<div class="kpi"><div class="label">Total Employees</div>'
                    f'<div class="row"><div class="value" style="color:{BLUE}">{total:,}</div>{ICON_PEOPLE(BLUE)}</div>'
                    f'<div class="sub">{rep["clean_cols"]} features after cleaning</div></div>', unsafe_allow_html=True)
    with k4.container(border=True):
        st.markdown(f'<div class="kpi"><div class="label">Top Risk Factor</div>'
                    f'<div class="row"><div class="value" style="font-size:1.3rem;color:{AMBER}">{pretty(top_factor)}</div>{ICON_STAR(AMBER)}</div>'
                    f'<div class="sub">{b["imp_pct"].iloc[0]:.0f}% of model importance</div></div>', unsafe_allow_html=True)

    st.write("")
    c1,c2,c3=st.columns([1.05,1.0,1.45])
    # Panel 1 — prediction form
    with c1.container(border=True):
        phead("1. Attrition Prediction","ph-blue")
        age=st.number_input("Age",18,65,32)
        roles=sorted(df["JobRole"].unique().tolist())
        role=st.selectbox("Job Role",roles,roles.index("Sales Executive") if "Sales Executive" in roles else 0)
        income=st.number_input("Monthly Income ($)",1000,20000,5200,step=100)
        yac=st.number_input("Years at Company",0,40,3)
        js=st.select_slider("Job Satisfaction (1-4)",[1,2,3,4],2)
        wlb=st.select_slider("Work-Life Balance (1-4)",[1,2,3,4],2)
        ot=st.selectbox("Overtime",["Yes","No"],0)
        yslp=st.number_input("Years Since Last Promotion",0,20,1)
        st.button("Predict Attrition Risk", use_container_width=True)
    emp={"Age":age,"MonthlyIncome":income,"YearsAtCompany":yac,"JobSatisfaction":js,
         "WorkLifeBalance":wlb,"YearsSinceLastPromotion":yslp,"JobRole":role,"OverTime":ot}
    prob,row=predict_one(b,emp); t=tier(prob); col={"High":RED,"Medium":AMBER,"Low":GREEN}[t]
    contrib=shap_row(b,row); topc=sorted(contrib.items(),key=lambda kv:abs(kv[1]),reverse=True)[:5]
    # Panel 2 — prediction result
    with c2.container(border=True):
        phead("Prediction Result","ph-green")
        st.markdown(f'<div class="badge" style="background:{col}14;color:{col};border:1px solid {col}">{t} Risk of Attrition</div>', unsafe_allow_html=True)
        st.markdown(f'<div style="margin:12px 0 2px;color:{MUTED};font-weight:600">Predicted Probability</div>'
                    f'<div style="font-size:2.6rem;font-weight:800;color:{col};line-height:1">{prob*100:.0f}%</div>', unsafe_allow_html=True)
        st.progress(min(int(prob*100),100))
        st.markdown(f'<div style="margin-top:10px;color:#33404e"><b>Model Used:</b> Random Forest</div>', unsafe_allow_html=True)
    # Panel 3 — SHAP
    with c3.container(border=True):
        phead("2. Explainable AI (SHAP)","ph-purple")
        tv=topc[::-1]
        fig=go.Figure(go.Bar(x=[v for _,v in tv],y=[pretty(k) for k,_ in tv],orientation="h",
                      marker_color=[RED if v>0 else BLUE for _,v in tv],
                      text=[f"{v:+.2f}" for _,v in tv],textposition="outside",cliponaxis=False))
        fig.update_layout(xaxis_title="← lowers risk     raises risk →",yaxis_title="")
        st.plotly_chart(style(fig,250,"Key factors influencing the prediction"), use_container_width=True)
        pos=[pretty(k) for k,v in sorted(contrib.items(),key=lambda kv:kv[1],reverse=True) if v>0][:3]
        st.markdown(f'<div class="why"><b>Why?</b> This employee is more likely to leave because of: '
                    f'{", ".join(pos) if pos else "no strong risk factors"}.</div>', unsafe_allow_html=True)

    c4,c5=st.columns([1,1.25])
    # Panel 4 — HR Decision Support
    with c4.container(border=True):
        phead("3. HR Decision Support","ph-green")
        st.markdown("**Recommended Actions**")
        for r in recs_for(emp): st.markdown(f"- {r}")
        st.markdown('<div class="note">These are recommendations for HR consideration, not automated decisions.</div>', unsafe_allow_html=True)
    # Panel 5 — Workforce Analytics
    with c5.container(border=True):
        phead("4. Workforce Analytics","ph-navy")
        a1,a2=st.columns(2)
        with a1:
            tn=ten[ten.index<=15]
            f1=go.Figure(go.Scatter(x=tn.index,y=tn.values,mode="lines+markers",line=dict(color=BLUE,width=2.5),marker=dict(size=5)))
            f1.update_layout(xaxis_title="Years at company",yaxis_title="% left")
            st.plotly_chart(style(f1,250,"Attrition by tenure"), use_container_width=True)
        with a2:
            imp=b["imp_pct"].head(5); imp.index=[pretty(i) for i in imp.index]
            st.plotly_chart(hbar(imp,"Top risk factors",xlab="% importance",color=PURPLE,height=250), use_container_width=True)

    # ---- Workforce overview: more charts ----
    st.write("")
    st.markdown('<div class="sec" style="border-radius:6px">Workforce overview</div>', unsafe_allow_html=True)
    g1,g2,g3=st.columns(3)
    g1.plotly_chart(hbar(rate_by(df,"Department"),"Attrition by department",height=300), use_container_width=True)
    g2.plotly_chart(hbar(rate_by(df,"JobRole"),"Attrition by job role",height=330), use_container_width=True)
    g3.plotly_chart(vbar(rate_by(df,"OverTime"),"Attrition by overtime",color=TEAL,height=300), use_container_width=True)
    g4,g5,g6=st.columns(3)
    incb=df.copy(); incb["band"]=pd.cut(incb["MonthlyIncome"],[0,3000,5000,8000,12000,1e9],labels=["<3k","3–5k","5–8k","8–12k","12k+"])
    g4.plotly_chart(vbar(rate_by(incb,"band"),"Attrition by income band",height=300), use_container_width=True)
    ageb=df.copy(); ageb["band"]=pd.cut(ageb["Age"],[17,25,35,45,55,100],labels=["18–25","26–35","36–45","46–55","55+"])
    g5.plotly_chart(vbar(rate_by(ageb,"band"),"Attrition by age band",height=300), use_container_width=True)
    if "JobSatisfaction" in df:
        g6.plotly_chart(vbar(rate_by(df,"JobSatisfaction"),"Attrition by job satisfaction",color=PURPLE,height=300), use_container_width=True)

    dep=rate_by(df,"Department"); rolr=rate_by(df,"JobRole"); otr=rate_by(df,"OverTime")
    summary([
        f"Overall attrition is <b>{overall:.1f}%</b> ({rep['n_leavers']} of {total}); the model flags <b>{at_risk}</b> employees at risk.",
        f"The sample employee shown is <b>{t.lower()} risk</b> at <b>{prob*100:.0f}%</b>, driven mainly by "
        f"{', '.join(pos) if pos else 'no strong factors'}.",
        f"Across the workforce, attrition is highest in <b>{dep.idxmax()}</b> ({dep.max():.1f}%) and the <b>{rolr.idxmax()}</b> role; "
        f"overtime raises it to <b>{otr.get('Yes',0):.1f}%</b> vs <b>{otr.get('No',0):.1f}%</b>.",
        "Adjust the form on the left to score any employee live — the result, SHAP factors and recommendations update instantly.",
    ])

# ============================================================================
# DATA CLEANING
# ============================================================================
elif page=="Data Cleaning":
    st.markdown('<div class="sec">1. Data cleaning — preparing the raw data</div>', unsafe_allow_html=True)
    st.write("Before any modelling, the raw dataset is checked and tidied. Each step is shown on your actual data.")
    cols=st.columns(4)
    for c,(lab,val,sub,color) in zip(cols,[("Raw Rows",f"{rep['rows']:,}","employee records",BLUE),
            ("Raw Columns",f"{rep['cols']}","fields in the file",BLUE),
            ("Missing Values",f"{rep['missing']}","empty cells",GREEN if rep['missing']==0 else RED),
            ("Duplicate Rows",f"{rep['dupes']}","repeated records",GREEN if rep['dupes']==0 else RED)]):
            else: c.container(f'count_heads == 5')
        with c.container(border=True):
            st.markdown(f'<div class="kpi"><div class="label">{lab}</div><div class="value" style="color:{color}">{val}</div><div class="sub">{sub}</div></div>', unsafe_allow_html=True)
    st.write("")
    if rep["missing"]==0 and rep["dupes"]==0:
        st.markdown('<div class="good">The data is clean: no missing values and no duplicate rows, so no records were filled in or removed.</div>', unsafe_allow_html=True)
    l,r=st.columns(2)
    with l.container(border=True):
        phead("Columns removed","ph-navy")
        st.write("**Constant columns** (same value for everyone):")
        for c in rep["const_cols"]: st.markdown(f"- `{c}` — value `{df[c].iloc[0]}` for all rows")
        if rep["id_col"]: st.markdown(f"**Identifier column:** `{rep['id_col']}` — {df[rep['id_col']].nunique():,} unique IDs")
        st.markdown(f'<div class="note">Removed <b>{len(rep["dropped"])}</b> columns; features go from <b>{rep["cols"]}</b> to <b>{rep["clean_cols"]}</b>.</div>', unsafe_allow_html=True)
    with r.container(border=True):
        phead("Target balance (Attrition)","ph-purple")
        figp=go.Figure(go.Pie(values=[rep["n_stayers"],rep["n_leavers"]],labels=["Stayed (No)","Left (Yes)"],
                      hole=.5,marker_colors=[BLUE,RED],sort=False,textinfo="label+percent"))
        st.plotly_chart(style(figp,300), use_container_width=True)
    imbalance=rep["n_stayers"]/max(rep["n_leavers"],1)
    summary([
        f"<b>{rep['rows']:,}</b> records retained — <b>{rep['missing']}</b> missing, <b>{rep['dupes']}</b> duplicates.",
        f"<b>{len(rep['dropped'])}</b> uninformative columns removed, leaving <b>{rep['clean_cols']}</b> features.",
        f"Imbalanced data: only <b>{rep['n_leavers']/rep['rows']*100:.1f}%</b> left (~{imbalance:.1f} stayers per leaver), so classes are rebalanced for training.",
        "After encoding and scaling, the data is numeric, balanced and model-ready.",
    ])

# ============================================================================
# DATA EXPLORATION
# ============================================================================
elif page=="Data Exploration":
    st.markdown('<div class="sec">2. Data exploration & analysis</div>', unsafe_allow_html=True)
    t1,t2,t3,t4,t5=st.tabs(["Who leaves?","Pay & tenure","Distributions","Satisfaction","Correlations"])
    with t1:
        c1,c2=st.columns(2)
        c1.plotly_chart(hbar(rate_by(df,"Department"),"Attrition by department"), use_container_width=True)
        c2.plotly_chart(hbar(rate_by(df,"JobRole"),"Attrition by job role",height=360), use_container_width=True)
        if "MaritalStatus" in df: c1.plotly_chart(hbar(rate_by(df,"MaritalStatus"),"Attrition by marital status",color=TEAL), use_container_width=True)
        if "BusinessTravel" in df: c2.plotly_chart(hbar(rate_by(df,"BusinessTravel"),"Attrition by business travel",color=TEAL), use_container_width=True)
    with t2:
        c1,c2=st.columns(2)
        inc=df.copy(); inc["band"]=pd.cut(inc["MonthlyIncome"],[0,3000,5000,8000,12000,1e9],labels=["<3k","3–5k","5–8k","8–12k","12k+"])
        c1.plotly_chart(vbar(rate_by(inc,"band"),"Attrition by income band"), use_container_width=True)
        ageb=df.copy(); ageb["band"]=pd.cut(ageb["Age"],[17,25,35,45,55,100],labels=["18–25","26–35","36–45","46–55","55+"])
        c2.plotly_chart(vbar(rate_by(ageb,"band"),"Attrition by age band"), use_container_width=True)
        if "StockOptionLevel" in df: c1.plotly_chart(vbar(rate_by(df,"StockOptionLevel"),"Attrition by stock option level",color=TEAL), use_container_width=True)
        c2.plotly_chart(vbar(rate_by(df,"OverTime"),"Attrition by overtime",color=TEAL), use_container_width=True)
    with t3:
        ncols=[c for c in ["Age","MonthlyIncome","YearsAtCompany","TotalWorkingYears","DistanceFromHome","YearsSinceLastPromotion"] if c in df.columns]
        rows=(len(ncols)+1)//2; fig=make_subplots(rows=rows,cols=2,subplot_titles=ncols,vertical_spacing=.12)
        for i,c in enumerate(ncols):
            for val,color in [("No",BLUE),("Yes",RED)]:
                fig.add_trace(go.Histogram(x=df[df["Attrition"]==val][c],name=val,marker_color=color,opacity=.7,showlegend=(i==0)),row=i//2+1,col=i%2+1)
        fig.update_layout(barmode="overlay",template="plotly_white",height=260*rows,font=dict(family=FONT,size=11),margin=dict(l=10,r=10,t=40,b=10),legend=dict(orientation="h",y=1.06,x=0))
        st.plotly_chart(fig, use_container_width=True)
    with t4:
        sats=[c for c in ["JobSatisfaction","EnvironmentSatisfaction","WorkLifeBalance","RelationshipSatisfaction","JobInvolvement"] if c in df.columns]
        cc=st.columns(2)
        for i,c in enumerate(sats): cc[i%2].plotly_chart(vbar(rate_by(df,c),f"Attrition by {c}",color=TEAL), use_container_width=True)
    with t5:
        num=df.select_dtypes("number").drop(columns=[c for c in rep["dropped"] if c in df.columns],errors="ignore").copy()
        num["Attrition"]=(df["Attrition"]=="Yes").astype(int); corr=num.corr(numeric_only=True)
        figc=px.imshow(corr,color_continuous_scale="RdBu_r",zmin=-1,zmax=1,aspect="auto")
        figc.update_layout(template="plotly_white",height=640,margin=dict(l=10,r=10,t=10,b=10),font=dict(family=FONT,size=10))
        st.plotly_chart(figc, use_container_width=True)
    otr=rate_by(df,"OverTime"); rolr=rate_by(df,"JobRole"); js_r=rate_by(df,"JobSatisfaction")
    cr=(df.select_dtypes("number").assign(A=(df["Attrition"]=="Yes").astype(int)).drop(columns=[c for c in rep["dropped"] if c in df.columns],errors="ignore").corr(numeric_only=True)["A"].drop("A").abs().sort_values(ascending=False).head(3))
    summary([
        f"Overtime is the clearest signal: <b>{otr.get('Yes',0):.1f}%</b> leave with overtime vs <b>{otr.get('No',0):.1f}%</b> without.",
        f"The <b>{rolr.idxmax()}</b> role has the highest attrition ({rolr.max():.1f}%).",
        f"Job-satisfaction level 1 leaves at <b>{js_r.get(1,0):.1f}%</b> vs <b>{js_r.get(4,0):.1f}%</b> at level 4.",
        f"Strongest numeric links with leaving: <b>{', '.join(cr.index)}</b>.",
    ])

# ============================================================================
# ATTRITION PREDICTION (focused page)
# ============================================================================
elif page=="Attrition Prediction":
    st.markdown('<div class="sec">3. Attrition prediction</div>', unsafe_allow_html=True)
    c1,c2=st.columns([1,1.1])
    with c1.container(border=True):
        phead("Enter employee details","ph-blue")
        age=st.number_input("Age",18,65,32); roles=sorted(df["JobRole"].unique().tolist())
        role=st.selectbox("Job Role",roles,roles.index("Sales Executive") if "Sales Executive" in roles else 0)
        income=st.number_input("Monthly Income ($)",1000,20000,5200,step=100)
        yac=st.number_input("Years at Company",0,40,3)
        js=st.select_slider("Job Satisfaction (1-4)",[1,2,3,4],2)
        wlb=st.select_slider("Work-Life Balance (1-4)",[1,2,3,4],2)
        ot=st.selectbox("Overtime",["Yes","No"],0); yslp=st.number_input("Years Since Last Promotion",0,20,1)
        st.button("Predict Attrition Risk", use_container_width=True)
    emp={"Age":age,"MonthlyIncome":income,"YearsAtCompany":yac,"JobSatisfaction":js,"WorkLifeBalance":wlb,
         "YearsSinceLastPromotion":yslp,"JobRole":role,"OverTime":ot}
    prob,row=predict_one(b,emp); t=tier(prob); col={"High":RED,"Medium":AMBER,"Low":GREEN}[t]
    contrib=shap_row(b,row); topc=sorted(contrib.items(),key=lambda kv:abs(kv[1]),reverse=True)[:6][::-1]
    with c2.container(border=True):
        phead("Prediction result","ph-green")
        st.markdown(f'<div class="badge" style="background:{col}14;color:{col};border:1px solid {col}">{t} Risk of Attrition</div>', unsafe_allow_html=True)
        st.markdown(f'### Predicted Probability: <span style="color:{col}">{prob*100:.0f}%</span>', unsafe_allow_html=True)
        st.progress(min(int(prob*100),100)); st.caption("Model: Random Forest  ·  Risk tier: "+t)
        fig=go.Figure(go.Bar(x=[v for _,v in topc],y=[pretty(k) for k,_ in topc],orientation="h",
                      marker_color=[RED if v>0 else BLUE for _,v in topc],text=[f"{v:+.2f}" for _,v in topc],textposition="outside",cliponaxis=False))
        fig.update_layout(xaxis_title="← lowers risk     raises risk →",yaxis_title="")
        st.plotly_chart(style(fig,300,"Why? Key factors"), use_container_width=True)
    with st.container(border=True):
        phead("Recommended HR actions","ph-green")
        for r in recs_for(emp): st.markdown(f"- {r}")
        st.markdown('<div class="note">Recommendations for HR consideration, not automated decisions.</div>', unsafe_allow_html=True)
    pos=[pretty(k) for k,v in sorted(contrib.items(),key=lambda kv:kv[1],reverse=True) if v>0][:3]
    summary([f"This employee is <b>{t} risk</b> at <b>{prob*100:.0f}%</b>.",
             f"Main risk-raising factors: <b>{', '.join(pos) if pos else 'none strong'}</b>.",
             "Recommended actions target the changeable factors behind the risk.",
             "A decision-support estimate — use it to start a conversation, not to act automatically."])

# ============================================================================
# EXPLAINABLE AI
# ============================================================================
elif page=="Explainable AI":
    st.markdown('<div class="sec">4. Explainable AI (SHAP)</div>', unsafe_allow_html=True)
    if HAS_SHAP and b["explainer"] is not None:
        sample=b["X"].sample(min(300,len(b["X"])),random_state=42); sv=np.array(b["explainer"].shap_values(sample))
        sv=sv[:,:,1] if sv.ndim==3 else (np.array(sv[1]) if isinstance(sv,list) else sv)
        ma=pd.Series(np.abs(sv).mean(0),index=b["features"]).sort_values().tail(12); ma.index=[pretty(i) for i in ma.index]
        st.plotly_chart(hbar(ma,xlab="average |SHAP| impact",pct=False), use_container_width=True); drv=ma.sort_values(ascending=False).head(3).index.tolist()
    else:
        imp=b["imp_pct"].head(12).copy(); imp.index=[pretty(i) for i in imp.index]
        st.plotly_chart(hbar(imp,xlab="% importance"), use_container_width=True); drv=imp.sort_values(ascending=False).head(3).index.tolist()
    st.markdown('<div class="note">SHAP shows how much, and in which direction, each factor pushes an employee\'s risk — making the model transparent.</div>', unsafe_allow_html=True)
    summary([f"The strongest overall drivers are <b>{', '.join(drv)}</b>.",
             "Most top drivers are changeable, which makes the model actionable.",
             "Per-employee explanations appear on the Prediction page."])

# ============================================================================
# HR DECISION SUPPORT
# ============================================================================
elif page=="HR Decision Support":
    st.markdown('<div class="sec">5. HR decision support</div>', unsafe_allow_html=True)
    flagged=data[data["risk"]>=.30].sort_values("risk",ascending=False)
    n_high=int((data["risk"]>=.60).sum()); n_med=len(flagged)-n_high
    cs=st.columns(3)
    for c,(lab,val,sub,color) in zip(cs,[("High risk (≥60%)",n_high,"act first",RED),("Medium risk (30–60%)",n_med,"monitor & engage",AMBER),("Total flagged",len(flagged),f"{len(flagged)/total*100:.1f}% of workforce",NAVY)]):
        with c.container(border=True): st.markdown(f'<div class="kpi"><div class="label">{lab}</div><div class="value" style="color:{color}">{val}</div><div class="sub">{sub}</div></div>', unsafe_allow_html=True)
    st.write("")
    with st.container(border=True):
        phead("Priority employees and suggested actions","ph-green")
        for _,e in flagged.head(15).iterrows():
            t=tier(e["risk"]); color={"High":RED,"Medium":AMBER}[t]; acts=[]
            if e.get("OverTime")=="Yes": acts.append("review overtime")
            if e.get("JobSatisfaction",3)<=2: acts.append("engagement chat")
            if e.get("WorkLifeBalance",3)<=2: acts.append("work-life review")
            if e.get("YearsSinceLastPromotion",0)>=4: acts.append("career development")
            if not acts: acts=["monitor"]
            st.markdown(f'<span class="pill" style="background:{color}18;color:{color}">{t}</span> {e.get("JobRole","")} · ${int(e.get("MonthlyIncome",0)):,} · risk {e["risk"]*100:.0f}%  →  {"; ".join(acts)}', unsafe_allow_html=True)
    summary([f"<b>{len(flagged)}</b> flagged at ≥30% risk: <b>{n_high}</b> high, <b>{n_med}</b> medium.",
             "High-risk staff are the first priority for a retention conversation.",
             "Suggested actions target changeable factors only.",
             "Recommendations for HR consideration, not automated decisions."])

# ============================================================================
# ANALYTICS & REPORTS
# ============================================================================
elif page=="Analytics & Reports":
    st.markdown('<div class="sec">6. Model performance</div>', unsafe_allow_html=True)
    m=b["metrics"]; cm=b["cm"]; cs=st.columns(4)
    for c,(lab,val,sub,color) in zip(cs,[("ROC-AUC",f"{m['ROC-AUC']:.2f}","ranking quality",BLUE),("Recall",f"{m['Recall']:.2f}","leavers caught",GREEN),("Precision",f"{m['Precision']:.2f}","flags correct",NAVY),("F1 Score",f"{m['F1']:.2f}","balance",AMBER)]):
        with c.container(border=True): st.markdown(f'<div class="kpi"><div class="label">{lab}</div><div class="value" style="color:{color}">{val}</div><div class="sub">{sub}</div></div>', unsafe_allow_html=True)
    st.write(""); c1,c2,c3=st.columns(3)
    with c1.container(border=True):
        phead("Confusion matrix","ph-navy")
        figcm=px.imshow(cm,text_auto=True,color_continuous_scale="Blues",x=["Pred: Stay","Pred: Leave"],y=["Actual: Stay","Actual: Leave"])
        figcm.update_layout(template="plotly_white",height=290,coloraxis_showscale=False,margin=dict(l=10,r=10,t=10,b=10),font=dict(family=FONT))
        st.plotly_chart(figcm, use_container_width=True)
    with c2.container(border=True):
        phead("ROC curve","ph-blue"); fpr,tpr=b["roc"]; fr=go.Figure()
        fr.add_trace(go.Scatter(x=fpr,y=tpr,line=dict(color=BLUE,width=2.5))); fr.add_trace(go.Scatter(x=[0,1],y=[0,1],line=dict(color=MUTED,dash="dash")))
        fr.update_layout(xaxis_title="False positive rate",yaxis_title="True positive rate"); st.plotly_chart(style(fr,290), use_container_width=True)
    with c3.container(border=True):
        phead("Precision–recall","ph-purple"); rc,pc=b["pr"]
        fp=go.Figure(go.Scatter(x=rc,y=pc,fill="tozeroy",line=dict(color=PURPLE,width=2))); fp.update_layout(xaxis_title="Recall",yaxis_title="Precision")
        st.plotly_chart(style(fp,290), use_container_width=True)
    with st.container(border=True):
        phead("At-risk employee list","ph-green")
        out=data[data["risk"]>=.30].copy(); out["risk_tier"]=out["risk"].apply(tier); out["risk_percent"]=(out["risk"]*100).round(1)
        cols=[c for c in ["JobRole","Department","MonthlyIncome","OverTime","JobSatisfaction","WorkLifeBalance","YearsSinceLastPromotion","risk_percent","risk_tier"] if c in out.columns]
        st.dataframe(out[cols].sort_values("risk_percent",ascending=False), use_container_width=True, height=300)
        st.download_button("Download at-risk list (CSV)", out[cols].to_csv(index=False).encode(),"at_risk_employees.csv","text/csv")
    tn,fp_,fn,tp=cm.ravel()
    summary([f"ROC-AUC <b>{m['ROC-AUC']:.2f}</b> — ranks a random leaver above a random stayer ~{m['ROC-AUC']*100:.0f}% of the time.",
             f"Caught <b>{tp}</b> of <b>{tp+fn}</b> actual leavers (recall {m['Recall']:.2f}) with <b>{fp_}</b> false alarms.",
             f"Precision <b>{m['Precision']:.2f}</b>: ~{m['Precision']*100:.0f}% of flags were genuine leavers; the threshold is tunable.",
             "Because leavers are rare, recall matters more here than raw accuracy."])

# ============================================================================
# ABOUT
# ============================================================================
else:
    st.markdown('<div class="sec">About this system</div>', unsafe_allow_html=True)
    m=b["metrics"]
    st.markdown(f"""
This dashboard takes an HR dataset from **raw file to retention action**:

1. **Data Cleaning** — missing values, duplicates, constant/ID columns, encoding.
2. **Data Exploration** — who leaves and why, before modelling.
3. **Attrition Prediction** — a **Random Forest** scores each employee (High / Medium / Low).
4. **Explainable AI (SHAP)** — the factors behind each prediction.
5. **HR Decision Support** — risk turned into changeable actions.
6. **Analytics & Reports** — performance and a downloadable at-risk list.

**Performance (test data):** ROC-AUC **{m['ROC-AUC']:.2f}** · Recall **{m['Recall']:.2f}** · Precision **{m['Precision']:.2f}** · F1 **{m['F1']:.2f}**
""")
    summary(["A full pipeline: cleaning, exploration, prediction, explanation, HR action.",
             "Every prediction is explainable, so HR sees the reasons behind a score.",
             "Decision support, not an automatic decision-maker — the final call rests with a person."], title="In short")
