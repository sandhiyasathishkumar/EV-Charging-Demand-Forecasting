import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from src.ui import insight, insight
from src import insights as read
from src.ui import INDIGO, PALETTE, chooser, clean, fmt_h, page_header, section

SEP_END = "2023-09-30 23:00"


def render(c, sel=None):
    page_header("Compare stations", "Pick up to three stations and a date to compare them side by side.")
    with st.container(border=True):
        sel = chooser(c, "s", station=False)
        sites = list(c.S.site_id)
        chosen = st.multiselect("Stations to compare", sites, default=[int(s) for s in c.T.nlargest(2, "kwh").site_id], max_selections=3, format_func=lambda i: f"Station {i}", key="cmp")
    if not chosen:
        st.info("Pick at least one station.")
        return
    section(f"Share of capacity used on {sel.day:%A %d %B}")
    hrs = pd.date_range(pd.Timestamp(sel.day), periods=24, freq="h")
    fig = go.Figure()
    for s, col in zip(chosen, PALETTE):
        fig.add_scatter(x=hrs.hour, y=100 * c.F.loc[hrs, s] / c.capS[s], name=f"Station {s}", line=dict(color=col, width=3))
    fig.add_hline(y=100, line_dash="dash", line_color="#ef4444", annotation_text="Full")
    fig.update_layout(xaxis_title="Hour of day", yaxis_title="% of capacity", legend=dict(orientation="h", y=1.12))
    st.plotly_chart(clean(fig, 380), width="stretch")
    insight(*read.cmp_lines(c, chosen, hrs))
    section("Station profile (September, real data)")
    sep = c.A.loc[:SEP_END]
    rows = [{"Station": f"Station {s}", "Chargers": int(c.nch[s]), "Capacity (kWh/h)": round(c.capS[s]), "Average demand (kWh/h)": round(sep[s].mean(), 1),
             "Busiest hour": fmt_h(int(sep[s].groupby(sep.index.hour).mean().idxmax())), "Highest hour (kWh)": round(sep[s].max(), 1)} for s in chosen]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    section("All stations: average demand in September")
    avg = sep.mean().rename("kwh").reset_index()
    avg.columns = ["site_id", "kwh"]
    avg = avg.sort_values("kwh", ascending=False)
    avg["station"] = "Station " + avg.site_id.astype(str)
    avg["picked"] = avg.site_id.isin(chosen).map({True: "Selected", False: "Other"})
    st.plotly_chart(clean(px.bar(avg, x="station", y="kwh", color="picked", color_discrete_map={"Selected": INDIGO, "Other": "#c7d2fe"}, labels={"kwh": "Average kWh per hour", "station": ""}).update_layout(showlegend=False), 380), width="stretch")
    insight(*read.cmp_all(avg, chosen))
