import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from src.ui import insight, insight
from src import insights as read
from src.ui import AMBER, CYAN, INDIGO, clean, fmt_h, page_header, section, stat

DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def render(c, sel=None):
    page_header("Charging data", "When people charge, where the demand is, and what sharing cars achieves.")
    k = st.columns(4)
    stat(k[0], "Busiest hour", fmt_h(int(c.H.kwh.idxmax())))
    stat(k[1], "Quietest hour", fmt_h(int(c.H.kwh.idxmin())))
    stat(k[2], "Busiest station", f"Station {int(c.T.loc[c.T.kwh.idxmax(), 'site_id'])}")
    stat(k[3], "Busiest day", DAYS[int(c.W.kwh.idxmax())])
    section("When people charge")
    a, b = st.columns(2, gap="large")
    a.plotly_chart(clean(px.line(c.H, x="hour", y="kwh", markers=True, title="Through the day", labels={"kwh": "Average kWh per station", "hour": "Hour of day"}, color_discrete_sequence=[INDIGO]), 360), width="stretch")
    insight(*read.hour_curve(c), col=a)
    b.plotly_chart(clean(px.bar(c.W.assign(day=DAYS), x="day", y="kwh", title="Through the week", labels={"kwh": "Average kWh", "day": ""}, color_discrete_sequence=[INDIGO]), 360), width="stretch")
    insight(*read.weekday(c), col=b)
    hm = c.HD.pivot(index="dow", columns="hour", values="kwh")
    hm.index = DAYS
    st.plotly_chart(clean(px.imshow(hm, aspect="auto", color_continuous_scale="Purples", title="Weekday by hour (darker means more charging)", labels=dict(x="Hour of day", y="", color="kWh")), 340), width="stretch")
    insight(*read.heat(c))
    section("Where the demand is")
    d1, d2 = st.columns(2, gap="large")
    top = c.T.nlargest(10, "kwh").assign(station=lambda d: "Station " + d.site_id.astype(str))
    d1.plotly_chart(clean(px.bar(top, x="kwh", y="station", orientation="h", title="10 busiest stations (total kWh)", color_discrete_sequence=[CYAN]).update_yaxes(autorange="reversed", title=""), 420), width="stretch")
    insight(*read.top_stations(c), col=d1)
    mp = c.S.merge(c.T, on="site_id")
    fig = go.Figure(go.Scattermap(lat=mp.latitude, lon=mp.longitude, mode="markers", text="Station " + mp.site_id.astype(str), hovertemplate="%{text}<extra></extra>",
                                  marker=dict(size=10 + 40 * mp.kwh / mp.kwh.max(), color=INDIGO, opacity=.6)))
    fig.update_layout(map=dict(style="carto-positron", zoom=9.2, center=dict(lat=float(mp.latitude.mean()), lon=float(mp.longitude.mean()))), margin=dict(t=0, b=0, l=0, r=0), height=420)
    d2.markdown("**Bigger circle means more total charging**")
    d2.plotly_chart(fig, width="stretch")
    insight(*read.spread(c), col=d2)
    st.plotly_chart(clean(px.line(c.WK, x="week", y="kwh", markers=True, title="Weekly trend (average kWh per station-hour)", labels={"kwh": "Average kWh", "week": ""}, color_discrete_sequence=[AMBER]), 340), width="stretch")
    insight(*read.weekly(c))
    section("Does sharing cars help?")
    s = c.R[["unmet_none", "unmet_forecast", "unmet_perfect"]].sum()
    r = st.columns(3)
    stat(r[0], "No sharing", f"{s.unmet_none:.0f} kWh unmet")
    stat(r[1], "Plan from busy-case forecast", f"{s.unmet_forecast:.0f} kWh ({100 * (s.unmet_forecast / s.unmet_none - 1):.0f}%)")
    stat(r[2], "Plan with perfect knowledge", f"{s.unmet_perfect:.0f} kWh ({100 * (s.unmet_perfect / s.unmet_none - 1):.0f}%)")
    st.caption("All of September, 10 km limit. Sharing works almost perfectly when the real demand is known. With forecasts the gain is smaller, because overloads are short spikes that are hard to predict.")
    insight(*read.sharing(c))
