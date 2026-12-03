import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from src.ui import insight, insight
from src import insights as read
from src.ui import AMBER, COLORS, INDIGO, INK, MUTED, chooser, clean, fmt_h, legend, page_header, status


def render(c, sel=None):
    page_header("How busy will the station be?", "Choose a station, a date and a time. We show what to expect.")
    with st.container(border=True):
        sel = chooser(c, "f")
    sid, ts = sel.sid, sel.ts
    cap = c.capS[sid]
    pred, act, last = c.F.loc[ts, sid], c.A.loc[ts, sid], c.LAST.loc[ts, sid]
    label = status(pred / cap)
    real = f"Real demand: <b>{act:.1f} kWh</b>" if not np.isnan(act) else "Real demand: not available yet (future date)"
    st.markdown(f"<div class='card' style='border-left:6px solid {COLORS[label]}'><span style='font-size:1.4rem;font-weight:600'>Station {sid}</span>"
                f"<span class='muted' style='margin-left:.8rem'>{ts:%A, %d %b %Y} · {fmt_h(ts.hour)}</span>"
                f"<div class='bigstat' style='margin-top:.5rem'>{pred:.1f}<span class='unit'> kWh expected</span></div>"
                f"<p style='margin:.5rem 0'><i class='dot' style='background:{COLORS[label]}'></i><b>{label}</b> &nbsp; Capacity about {cap:.0f} kWh per hour ({c.nch[sid]} chargers)</p>"
                f"<p class='muted' style='margin:0'>Same hour last week: {last:.1f} kWh. {real}</p></div>", unsafe_allow_html=True)
    hrs = pd.date_range(pd.Timestamp(ts.date()), periods=24, freq="h")
    qh = c.F.loc[hrs, sid].idxmin()
    st.markdown(f"<div class='note' style='border-left-color:{INDIGO};background:#eef2ff'>Tip: around <b>{fmt_h(qh.hour)}</b> it should be quieter (about {c.F.loc[qh, sid]:.1f} kWh instead of {pred:.1f}).</div>", unsafe_allow_html=True)
    st.caption(f"How reliable is this? In our September test, forecasts were off by about {c.BEST.MAE:.1f} kWh per station-hour on average. It is a good estimate, not an exact count.")
    t1, t2, t3 = st.tabs(["Through the day", "Hour by hour", "Next 7 days"])
    with t1:
        fig = go.Figure()
        fig.add_scatter(x=hrs.hour, y=c.F.loc[hrs, sid], name="Our forecast", line=dict(color=INDIGO, width=3))
        fig.add_scatter(x=hrs.hour, y=c.LAST.loc[hrs, sid], name="Same day last week", line=dict(color="#9aa3ad", dash="dash"))
        if c.A.loc[hrs, sid].notna().any():
            fig.add_scatter(x=hrs.hour, y=c.A.loc[hrs, sid], name="Real demand", line=dict(color=AMBER, dash="dot", width=2.5))
        fig.add_hline(y=cap, line_dash="dash", line_color=COLORS["Very busy"], annotation_text="Charger capacity")
        fig.add_vline(x=ts.hour, line_dash="dot", line_color=MUTED)
        fig.update_layout(xaxis_title="Hour of day", yaxis_title="kWh", legend=dict(orientation="h", y=1.12))
        st.plotly_chart(clean(fig, 400), width="stretch")
        insight(*read.fc_day(c, sid, hrs, cap))
        st.caption("The dotted vertical line marks the time you chose. The dashed red line is the charger capacity.")
    with t2:
        vals = c.F.loc[hrs, sid].values / cap
        cells = "".join(f"<div style='background:{COLORS[status(v)]};{'outline:3px solid ' + INK + ';outline-offset:1px;' if h == ts.hour else ''}'></div>" for h, v in enumerate(vals))
        labs = "".join(f"<span>{fmt_h(h).replace(' ', '').lower() if h % 3 == 0 else ''}</span>" for h in range(24))
        st.markdown(f"<div class='strip'>{cells}</div><div class='strip-l'>{labs}</div>", unsafe_allow_html=True)
        legend()
        insight(*read.fc_strip(c, sid, hrs, cap))
        st.caption("Each box is one hour of the day. The outlined box is the time you chose.")
    with t3:
        s0 = pd.Timestamp(ts.date())
        dd = c.F[sid].resample("D").sum().loc[s0:s0 + pd.Timedelta(days=6)].reset_index()
        dd.columns = ["day", "kwh"]
        dd["label"] = dd.day.dt.strftime("%a %d %b")
        st.plotly_chart(clean(px.bar(dd, x="label", y="kwh", labels={"kwh": "Expected kWh per day", "label": ""}, color_discrete_sequence=[INDIGO]), 400), width="stretch")
        insight(*read.fc_week(dd))
