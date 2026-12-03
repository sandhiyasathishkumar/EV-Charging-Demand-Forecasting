"""Look and feel: light theme, banner, number cards, big readable text."""
from pathlib import Path
import plotly.express as px
import streamlit as st

ASSETS = Path(__file__).resolve().parent.parent / "assets"
INDIGO, GREEN, AMBER, RED, CYAN = "#4f46e5", "#10b981", "#f59e0b", "#ef4444", "#06b6d4"
INK, MUTED, LINE = "#1f2937", "#6b7280", "#e4e7f5"
COLORS = {"Quiet": GREEN, "Fairly busy": AMBER, "Very busy": RED}
PALETTE = [INDIGO, CYAN, AMBER, RED, GREEN, "#8b5cf6", "#ec4899"]
CARD_COLORS = [INDIGO, GREEN, AMBER, RED]
px.defaults.template = "plotly_white"
px.defaults.color_discrete_sequence = PALETTE

CSS = f"""<style>
html{{font-size:19px}}
.stApp{{background:#f6f8ff}}
.block-container{{max-width:1040px;padding:1.6rem 2rem 3rem}}
[data-testid="stSidebar"]{{background:#fff;border-right:1px solid {LINE}}}
.logo{{display:flex;gap:.7rem;align-items:center;margin-bottom:1.1rem}}.logo svg{{width:2.5rem;height:2.5rem;flex:0 0 2.5rem}}
.logo b{{display:block;font-size:1.1rem;line-height:1.2}}.logo small{{color:{MUTED};font-size:.78rem;line-height:1.2;display:block;margin-top:.15rem}}
.nav-h{{font-size:.8rem;color:{MUTED};letter-spacing:.04em;margin:1.1rem 0 .25rem .5rem}}
[data-testid="stSidebar"] .stButton{{margin-bottom:2px}}
[data-testid="stSidebar"] .stButton button{{justify-content:flex-start;text-align:left;border:0;background:transparent;box-shadow:none;padding:.5rem .8rem;border-radius:9px;width:100%;color:#374151}}
[data-testid="stSidebar"] .stButton button div{{justify-content:flex-start;width:100%}}
[data-testid="stSidebar"] .stButton button:hover{{background:#eef0fb}}
[data-testid="stSidebar"] .stButton button[data-testid="stBaseButton-primary"]{{background:{INDIGO};color:#fff}}
[data-testid="stSidebar"] .stButton button[data-testid="stBaseButton-primary"] *{{color:#fff !important}}
.side-h{{margin:1.2rem 0 .3rem;padding-top:.9rem;border-top:1px solid {LINE};font-weight:600;font-size:.95rem}}
.hero{{display:flex;align-items:center;justify-content:space-between;gap:1.5rem;background:linear-gradient(120deg,#4338ca 0%,#4f46e5 50%,#6366f1 100%);color:#fff;padding:1.5rem 2rem;border-radius:18px;margin-bottom:1.1rem}}
.hero h1{{color:#fff !important;margin:0 0 .4rem;padding:0;font-size:2.2rem;line-height:1.2}}.hero p{{margin:0;color:#e0e7ff;font-size:1.1rem;max-width:42rem}}
.hero .art{{flex:0 0 250px}}.hero .art svg{{width:100%;height:auto;display:block}}
.chip{{display:inline-block;background:rgba(255,255,255,.18);padding:.2rem .8rem;border-radius:999px;margin:.9rem .5rem 0 0;font-size:.82rem}}
.kpi{{background:#fff;border:1px solid {LINE};border-top:4px solid {INDIGO};border-radius:12px;padding:.7rem 1rem}}
.kpi small{{display:block;color:{MUTED};font-size:.82rem}}.kpi b{{font-size:1.9rem;color:{INK};line-height:1.25}}
.card{{background:#fff;border:1px solid {LINE};border-radius:12px;padding:1rem 1.2rem;margin-bottom:.8rem}}.card h3{{margin:.2rem 0 .4rem;padding:0;font-size:1.3rem}}
.card .icon svg{{width:2.3rem;height:2.3rem;margin-bottom:.4rem}}
.sec{{font-size:1.5rem;font-weight:600;color:{INK};margin:1.8rem 0 .7rem}}
.bigstat{{font-size:4.4rem;line-height:1;font-weight:700;color:{INK}}}.unit{{font-size:1.4rem;color:{MUTED};font-weight:500}}
.dot{{display:inline-block;width:.8rem;height:.8rem;border-radius:50%;margin-right:.45rem}}
.dl{{display:grid;grid-template-columns:auto 1fr;gap:.4rem 1.4rem;margin-top:1rem}}.dl dt{{color:{MUTED}}}.dl dd{{margin:0;font-weight:600}}
.strip{{display:grid;grid-template-columns:repeat(24,1fr);gap:3px}}.strip div{{height:2.6rem;border-radius:4px}}
.strip-l{{display:grid;grid-template-columns:repeat(24,1fr);gap:3px;font-size:.7rem;color:{MUTED};margin-top:.2rem}}
.row{{display:flex;align-items:center;gap:.9rem;padding:.5rem 0;border-bottom:1px solid #eef0fb}}.row span:first-child{{width:6.2rem}}.row span:last-child{{width:3.2rem;text-align:right;font-weight:600}}
.bar{{height:.6rem;border-radius:4px;background:#e8eaf6;flex:1;overflow:hidden}}.bar i{{display:block;height:100%}}
.legend{{color:{MUTED};font-size:.85rem;margin-top:.3rem}}.legend span{{margin-right:1.1rem}}
.note{{border-left:4px solid {AMBER};padding:.6rem 1rem;background:#fffbeb;border-radius:0 8px 8px 0;margin:.4rem 0 1rem}}
.insight{{background:#eef2ff;border-left:4px solid {INDIGO};border-radius:0 10px 10px 0;padding:.65rem 1rem;margin:.3rem 0 1.2rem;font-size:.95rem;line-height:1.5}}.insight p{{margin:0 0 .35rem}}.insight p:last-child{{margin:0}}
.muted{{color:{MUTED}}}
.stTabs [data-baseweb="tab"] p{{font-size:1.02rem;font-weight:600}}
.stTabs [aria-selected="true"] p{{color:{INDIGO}}}.stTabs [data-baseweb="tab-highlight"]{{background:{INDIGO}}}
</style>"""
_n = [0]
_quiet = [False]


def inject_css():
    st.markdown(CSS, unsafe_allow_html=True)


def svg(name):
    return " ".join((ASSETS / f"{name}.svg").read_text(encoding="utf-8").split())


def page_header(title, lede, art=None, chips=()):
    _n[0] = 0
    if _quiet[0]:
        return
    a = f"<div class='art'>{svg(art)}</div>" if art else ""
    ch = "".join(f"<span class='chip'>{c}</span>" for c in chips)
    st.markdown(f"<div class='hero'><div><h1>{title}</h1><p>{lede}</p>{ch}</div>{a}</div>", unsafe_allow_html=True)


def stat(col, label, value, color=None):
    color = color or CARD_COLORS[_n[0] % 4]
    _n[0] += 1
    col.markdown(f"<div class='kpi' style='border-top-color:{color}'><small>{label}</small><b>{value}</b></div>", unsafe_allow_html=True)


def section(title):
    _n[0] = 0
    st.markdown(f"<div class='sec'>{title}</div>", unsafe_allow_html=True)


def fmt_h(h):
    return f"{(h % 12) or 12} {'AM' if h < 12 else 'PM'}"


def status(ratio):
    return "Quiet" if ratio < .35 else "Fairly busy" if ratio < .75 else "Very busy"


def legend():
    st.markdown("<div class='legend'>" + "".join(f"<span><i class='dot' style='background:{c}'></i>{k}</span>" for k, c in COLORS.items()) + "</div>", unsafe_allow_html=True)


def clean(fig, height=None):
    fig.update_layout(font=dict(size=15, color=INK), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      margin=dict(t=40, b=10, l=10, r=10), height=height, title_font=dict(size=17))
    fig.update_xaxes(gridcolor="#eef0fb", zeroline=False)
    fig.update_yaxes(gridcolor="#eef0fb", zeroline=False)
    return fig


def chooser(c, key, station=True):
    """Station / date / time pickers shown on the page itself."""
    from types import SimpleNamespace
    import pandas as pd
    sites = list(c.S.site_id)
    busiest = int(c.T.loc[c.T.kwh.idxmax(), "site_id"])
    cols = st.columns(3 if station else 2)
    i = 0
    sid = busiest
    if station:
        sid = cols[0].selectbox("Station", sites, index=sites.index(busiest), format_func=lambda s: f"Station {s}", key=f"{key}_station")
        i = 1
    day = cols[i].date_input("Date", c.DEF.date(), min_value=c.first, max_value=c.last, key=f"{key}_date")
    hr = cols[i + 1].selectbox("Time", range(24), index=c.DEF.hour, format_func=fmt_h, key=f"{key}_hour")
    return SimpleNamespace(sid=sid, day=day, hr=hr, ts=pd.Timestamp(day) + pd.Timedelta(hours=hr))


def insight(inference, tip, col=None):
    """Plain-words reading of the chart above it: what it shows, and why it matters."""
    (col or st).markdown(f"<div class='insight'><p><b>Inference:</b> {inference}</p><p><b>Insight:</b> {tip}</p></div>", unsafe_allow_html=True)
