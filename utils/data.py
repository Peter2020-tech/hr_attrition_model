# utils/data.py

import pandas as pd
import numpy as np
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (roc_auc_score, recall_score, precision_score,
                             f1_score, confusion_matrix, roc_curve, precision_recall_curve)

try:
    import shap
    HAS_SHAP = True
except Exception:
    HAS_SHAP = False

ID_COL = "EmployeeNumber"
FORM_NUM = ["Age", "MonthlyIncome", "YearsAtCompany", "JobSatisfaction",
            "WorkLifeBalance", "YearsSinceLastPromotion"]
FORM_CAT = ["JobRole", "OverTime"]

PRETTY = {
    "MonthlyIncome": "Monthly Income",
    "YearsAtCompany": "Years at Company",
    "JobSatisfaction": "Job Satisfaction",
    "WorkLifeBalance": "Work-Life Balance",
    "YearsSinceLastPromotion": "Years Since Promotion",
    "OverTime": "Overtime"
}

def pretty(n):
    if n.startswith("JobRole_"):
        return "Role: " + n.replace("JobRole_", "")
    if n == "OverTime_Yes":
        return "Overtime"
    return PRETTY.get(n, n)

@st.cache_data(show_spinner=False)
def load_data(f):
    return pd.read_csv(f)

@st.cache_data(show_spinner=False)
def clean_report(df):
    const = [c for c in df.columns if df[c].nunique(dropna=False) <= 1]
    drop = const + ([ID_COL] if ID_COL in df.columns else [])
    return {
        "rows": len(df),
        "cols": df.shape[1],
        "missing": int(df.isna().sum().sum()),
        "dupes": int(df.duplicated().sum()),
        "const_cols": const,
        "id_col": ID_COL if ID_COL in df.columns else None,
        "n_leavers": int((df["Attrition"] == "Yes").sum()),
        "n_stayers": int((df["Attrition"] == "No").sum()),
        "dropped": drop,
        "clean_cols": df.shape[1] - len(drop)
    }

@st.cache_resource(show_spinner=True)
def train_model(df):
    data = df.copy()
    data["target"] = (data["Attrition"] == "Yes").astype(int)
    X = pd.get_dummies(data[FORM_NUM + FORM_CAT], columns=FORM_CAT, drop_first=True)
    feat = list(X.columns)
    y = data["target"]

    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    model = RandomForestClassifier(
        n_estimators=300, max_depth=16, min_samples_leaf=1,
        class_weight="balanced", random_state=42, n_jobs=-1
    )
    model.fit(Xtr, ytr)

    proba = model.predict_proba(Xte)[:, 1]
    pred = (proba >= 0.5).astype(int)

    metrics = {
        "ROC-AUC": roc_auc_score(yte, proba),
        "Recall": recall_score(yte, pred),
        "Precision": precision_score(yte, pred, zero_division=0),
        "F1": f1_score(yte, pred, zero_division=0)
    }

    cm = confusion_matrix(yte, pred)
    fpr, tpr, _ = roc_curve(yte, proba)
    pr_p, pr_r, _ = precision_recall_curve(yte, proba)

    model.fit(X, y)
    data["risk"] = model.predict_proba(X)[:, 1]

    imp = pd.Series(model.feature_importances_, index=feat).sort_values(ascending=False)
    imp_pct = (imp / imp.sum() * 100).round(1)

    explainer = None
    if HAS_SHAP:
        try:
            explainer = shap.TreeExplainer(model)
        except Exception:
            explainer = None

    return {
        "model": model,
        "features": feat,
        "X": X,
        "data": data,
        "metrics": metrics,
        "imp_pct": imp_pct,
        "explainer": explainer,
        "cm": cm,
        "roc": (fpr, tpr),
        "pr": (pr_r, pr_p)
    }

def shap_row(b, row):
    if b["explainer"] is not None:
        try:
            sv = np.array(b["explainer"].shap_values(row))
            vals = sv[0, :, 1] if sv.ndim == 3 else (np.array(sv[1])[0] if isinstance(sv, list) else sv[0])
            return dict(zip(b["features"], np.ravel(vals)))
        except Exception:
            pass
    base = b["X"].mean()
    return {
        f: b["model"].feature_importances_[b["features"].index(f)] * np.sign(float(row[f].iloc[0]) - float(base[f]))
        for f in b["features"]
    }

def predict_one(b, emp):
    row = pd.get_dummies(pd.DataFrame([emp]), columns=FORM_CAT).reindex(columns=b["features"], fill_value=0)
    return float(b["model"].predict_proba(row)[:, 1][0]), row

def tier(p):
    return "High" if p >= 0.60 else ("Medium" if p >= 0.30 else "Low")

def rate_by(df, col):
    return (df.assign(f=(df["Attrition"] == "Yes").astype(int))
              .groupby(col)["f"].mean().mul(100).round(1))

def recs_for(emp):
    r = []
    if emp["OverTime"] == "Yes":
        r.append("Review workload and consider reducing overtime.")
    if emp["YearsSinceLastPromotion"] >= 4:
        r.append("Discuss career development opportunities.")
    if emp["JobSatisfaction"] <= 2:
        r.append("Conduct an employee engagement survey.")
    if emp["WorkLifeBalance"] <= 2:
        r.append("Review work-life balance arrangements.")
    if not r:
        r.append("Maintain normal engagement; no major changeable risks.")
    return r