import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from src.ui import insight, insight
from src import insights as read
from src.core import plan_moves, apply_plan
from src.maps import station_map
from src.ui import AMBER, COLORS, chooser, clean, fmt_h, page_header, section, stat


def render(c, sel):
    page_header("Smart allocation", "When a station will be too full, the extra cars are sent to nearby stations that have free chargers. This correction step is called recourse.")
    sel = chooser(c, "p", station=False)
    with st.expander("Settings"):
        a, b = st.columns(2)
        maxkm = a.slider("Farthest station a car can be sent to (km)", 1, 30, 10)
        margin = b.slider("Extra safety margin (%)", 0, 50, 0)
        st.caption("The plan uses a busy-case forecast: demand that is exceeded only about 5% of the time.")
    ts = sel.ts
    f = c.FP.loc[ts].values * (1 + margin / 100)
    over, spare = np.maximum(f - c.cap, 0), np.maximum(c.cap - f, 0)
    x = plan_moves(over, spare, c.D, maxkm)
    n_over = int((over > 0).sum())
    if n_over:
        st.markdown(f"<p style='font-size:1.25rem'>On {ts:%A %d %B} at {fmt_h(ts.hour)}, <b>{n_over} station{'s' if n_over > 1 else ''}</b> may be too full. "
                    f"The plan can move <b>{x.sum():.0f} of {over.sum():.0f} kWh</b> to nearby stations.</p>", unsafe_allow_html=True)
    else:
        st.markdown(f"<div class='note'>No station is expected to be too full on {ts:%A %d %B} at {fmt_h(ts.hour)}. Pick a busier time above, or raise the safety margin.</div>", unsafe_allow_html=True)
    k = st.columns(4)
    stat(k[0], "Stations too full", n_over)
    stat(k[1], "Stations with free chargers", int((spare > 0.5 * c.cap).sum()))
    stat(k[2], "Extra demand", f"{over.sum():.0f} kWh")
    stat(k[3], "Can be moved", f"{x.sum():.0f} kWh")
    i, j = np.nonzero(x > 0.01)
    ids = c.S.site_id.values
    mv = pd.DataFrame({"From": ["Station " + str(ids[a]) for a in i], "To": ["Station " + str(ids[b]) for b in j], "kWh": x[i, j].round(1), "km": c.D[i, j].round(1)}).sort_values("kWh", ascending=False)
    section("Where the cars go")
    ratio = f / c.cap
    colors = [COLORS["Very busy"] if o > 0 else COLORS["Quiet"] if s > 0.5 * cc else "#a9b0b7" for o, s, cc in zip(over, spare, c.cap)]
    hover = [f"Station {a}<br>{r * 100:.0f}% of capacity" for a, r in zip(ids, ratio)]
    left, right = st.columns([1.5, 1], gap="large")
    with left:
        st.plotly_chart(station_map(c, colors, hover, moves=[(a, b, x[a, b]) for a, b in zip(i, j)], height=460), width="stretch")
        st.markdown("<div class='legend'><span><i class='dot' style='background:%s'></i>too full</span><span><i class='dot' style='background:%s'></i>free chargers</span><span><i class='dot' style='background:#a9b0b7'></i>normal</span><span>Lines show cars being sent</span></div>" % (COLORS["Very busy"], COLORS["Quiet"]), unsafe_allow_html=True)
        insight(*read.plan_map(mv, n_over, over.sum(), x.sum(), maxkm), col=left)
    with right:
        st.markdown("**Suggested moves**")
        if len(mv):
            st.dataframe(mv, hide_index=True, width="stretch", height=380)
        else:
            st.caption("Nothing to move at this time." if not n_over else "No nearby station has enough free chargers.")
    if len(mv):
        by = mv.groupby("From", as_index=False)["kWh"].sum()
        section("Biggest moves")
        st.plotly_chart(clean(px.bar(by, x="kWh", y="From", orientation="h", color_discrete_sequence=[AMBER]).update_yaxes(title="", autorange="reversed"), 90 + 45 * len(by)), width="stretch")
        insight(*read.plan_bars(mv))
    real = c.A.loc[ts].values
    if not np.isnan(real).any():
        o, s = np.maximum(real - c.cap, 0), np.maximum(c.cap - real, 0)
        section("Check against what really happened")
        n1, n2, _ = st.columns(3)
        stat(n1, "Real unmet demand, no sharing", f"{o.sum():.1f} kWh")
        stat(n2, "After our plan", f"{o.sum() - apply_plan(x, o, s).sum():.1f} kWh")
        st.caption("Recourse: the plan is made from forecasts, then corrected once the real demand is known.")
        insight(*read.plan_check(o.sum(), o.sum() - apply_plan(x, o, s).sum()))
