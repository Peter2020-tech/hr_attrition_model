# utils/styles.py

INK = "#16263a"
NAVY = "#1f3a5f"
BLUE = "#2d6cdf"
GREEN = "#2e9b63"
PURPLE = "#6a3fb0"
RED = "#e23b3b"
AMBER = "#e08a1e"
TEAL = "#2a8c82"
MUTED = "#6a7482"
GRID = "#eef1f5"
SIDEBG = "#16233f"
FONT = "Helvetica, Arial, sans-serif"

LOGO = """<svg width="54" height="54" viewBox="0 0 54 54" xmlns="http://www.w3.org/2000/svg">
<circle cx="17" cy="15" r="7" fill="#2d6cdf"/><circle cx="29" cy="17" r="6" fill="#2a8c82"/>
<path d="M6 40c0-7 5-11 11-11s11 4 11 11v3H6z" fill="#2d6cdf"/>
<path d="M20 42c0-6 4-10 9-10s9 4 9 10v2H20z" fill="#2a8c82"/>
<path d="M34 44V30h5v14zM41 44V24h5v20zM48 44V18h5v26z" fill="#2e9b63"/>
<path d="M34 30l6-6 4 3 8-9" stroke="#2e9b63" stroke-width="2.4" fill="none" stroke-linecap="round"/>
</svg>"""

CUSTOM_CSS = f"""
<style>
.block-container {{padding-top:1rem; padding-bottom:2rem; max-width:1500px;}}
html, body, [class*="css"] {{font-family:{FONT};}}
#MainMenu, footer, [data-testid="stToolbar"] {{visibility:hidden;}}
header[data-testid="stHeader"] {{background:transparent;}}
[data-testid="stExpandSidebarButton"] {{visibility:visible !important; opacity:1 !important;}}
[data-testid="stExpandSidebarButton"] button {{visibility:visible !important; opacity:1 !important;
    background:#eef1f6; border:1px solid #d9dee7; color:{NAVY}; box-shadow:0 1px 3px rgba(0,0,0,.12);}}
section[data-testid="stSidebar"] {{background:{SIDEBG};}}
section[data-testid="stSidebar"] * {{color:#e6ecf5;}}
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] {{background:#223457; border:1px dashed #44608c;}}
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] * {{color:#dfe6f0 !important;}}
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button {{background:#2d6cdf; color:#fff; border:none;}}
.topbar {{display:flex; align-items:center; justify-content:space-between; gap:16px; margin-bottom:12px;}}
.brand {{display:flex; align-items:center; gap:14px;}}
.brand .t1 {{font-size:1.5rem; font-weight:800; color:#1481f7; line-height:1.15;}}
.brand .t2 {{color:{MUTED}; font-size:.95rem; font-weight:600; letter-spacing:.5px;}}
.status {{display:flex; align-items:center; gap:18px;}}
.conn {{color:#1481f7; font-weight:600; font-size:.9rem;}}
.conn .d {{height:9px;width:9px;border-radius:50%;background:#1481f7;display:inline-block;margin-right:6px;}}
.who {{background:#eef1f6;border:1px solid #e0e5ec;border-radius:22px;padding:7px 16px;font-weight:600;color:#33404e;font-size:.9rem;}}
.ph {{margin:-16px -16px 14px -16px; padding:10px 16px; color:#fff; font-weight:700; font-size:1.0rem; border-radius:8px 8px 0 0;}}
.ph-blue{{background:{BLUE}}} .ph-green{{background:{GREEN}}} .ph-purple{{background:{PURPLE}}}
.ph-navy{{background:{NAVY}}} .ph-teal{{background:{TEAL}}}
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
"""

def phead(text, cls):
    import streamlit as st
    st.markdown(f'<div class="ph {cls}">{text}</div>', unsafe_allow_html=True)

def summary(points, title="Summary — key takeaways"):
    import streamlit as st
    st.markdown(f'<div class="summary"><h4>{title}</h4><ul>'
                + "".join(f"<li>{p}</li>" for p in points) + "</ul></div>", unsafe_allow_html=True)

def ICON_PEOPLE(c):
    return (f'<svg width="40" height="40" viewBox="0 0 40 40"><circle cx="13" cy="13" r="6" fill="{c}"/>'
            f'<circle cx="26" cy="15" r="5" fill="{c}"/><path d="M3 34c0-6 4-9 10-9s10 3 10 9z" fill="{c}"/>'
            f'<path d="M20 34c0-5 3-8 8-8s9 3 9 8z" fill="{c}" opacity=".75"/></svg>')

def ICON_STAR(c):
    return (f'<svg width="38" height="38" viewBox="0 0 38 38"><path d="M19 3l5 10 11 1-8 7 2 11-10-6-10 6 2-11-8-7 11-1z" fill="{c}"/></svg>')