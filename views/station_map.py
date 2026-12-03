import streamlit as st
from src.ui import insight, insight
from src import insights as read
from src.maps import station_map
from src.ui import COLORS, chooser, legend, page_header, status


def render(c, sel=None):
    page_header("Station map", "All charging stations on the map, coloured by how busy they are at the time you choose.")
    with st.container(border=True):
        sel = chooser(c, "m", station=False)
    ratio = c.F.loc[sel.ts].values / c.cap
    labels = [status(r) for r in ratio]
    hover = [f"Station {i}<br>{r * 100:.0f}% of capacity" for i, r in zip(c.S.site_id, ratio)]
    st.plotly_chart(station_map(c, [COLORS[l] for l in labels], hover, height=500), width="stretch")
    legend()
    insight(*read.map_now(list(c.S.site_id), ratio))
    st.markdown("**Busiest stations at this time**")
    order = ratio.argsort()[::-1][:7]
    st.markdown("".join(f"<div class='row'><span>Station {c.S.site_id.values[i]}</span><div class='bar'><i style='width:{min(ratio[i], 1) * 100:.0f}%;background:{COLORS[labels[i]]}'></i></div><span>{ratio[i] * 100:.0f}%</span></div>" for i in order), unsafe_allow_html=True)
    st.caption("Share of each station's charging capacity expected to be used.")
