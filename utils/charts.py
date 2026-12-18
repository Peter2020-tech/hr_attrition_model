# utils/charts.py

import plotly.graph_objects as go
from utils.styles import BLUE, NAVY, GRID, FONT, INK

def style(fig, height=320, title=None):
    fig.update_layout(
        template="plotly_white",
        height=height,
        font=dict(family=FONT, size=12, color="#33404e"),
        title=dict(text=title, font=dict(size=14, color=INK)) if title else None,
        margin=dict(l=10, r=30, t=44 if title else 14, b=10),
        coloraxis_showscale=False,
        showlegend=False
    )
    fig.update_xaxes(gridcolor=GRID, zeroline=False)
    fig.update_yaxes(gridcolor=GRID, zeroline=False)
    return fig

def hbar(series, title=None, xlab="% who left", color=BLUE, highlight=True, pct=True, height=None):
    s = series.sort_values()
    mx = s.max()
    colors = [NAVY if (highlight and v == mx) else color for v in s.values]
    txt = [f"{v:.1f}%" if pct else f"{v:,.0f}" for v in s.values]
    fig = go.Figure(go.Bar(
        x=s.values,
        y=[str(i) for i in s.index],
        orientation="h",
        marker_color=colors,
        text=txt,
        textposition="outside",
        cliponaxis=False,
        textfont=dict(size=11)
    ))
    fig.update_layout(xaxis_title=xlab, yaxis_title="")
    return style(fig, height or max(240, 42 * len(s)), title)

def vbar(series, title=None, ylab="% who left", color=BLUE, highlight=True, pct=True, height=320):
    s = series
    mx = s.max()
    colors = [BLUE if (highlight and v == mx) else color for v in s.values]
    txt = [f"{v:.1f}%" if pct else f"{v:,.0f}" for v in s.values]
    fig = go.Figure(go.Bar(
        x=[str(i) for i in s.index],
        y=s.values,
        marker_color=colors,
        text=txt,
        textposition="outside",
        cliponaxis=False,
        textfont=dict(size=11)
    ))
    fig.update_layout(xaxis_title="", yaxis_title=ylab)
    return style(fig, height, title)

def sparkline(vals, w=150, h=38, color=BLUE):
    if len(vals) < 2:
        return ""
    lo, hi = min(vals), max(vals)
    rng = (hi - lo) or 1
    pts = " ".join(
        f"{i/(len(vals)-1)*w:.1f},{h-6-(v-lo)/rng*(h-12):.1f}"
        for i, v in enumerate(vals)
    )
    last = pts.split()[-1]
    return (
        f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}">'
        f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="2"/>'
        f'<circle cx="{last.split(",")[0]}" cy="{last.split(",")[1]}" r="3" fill="{color}"/>'
        f'</svg>'
    )