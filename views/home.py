import streamlit as st
from src.ui import fmt_h, page_header, section


def go(page):
    st.session_state.page = page


def render(c, sel=None):
    page_header("Know how busy your charging station will be", "Pick a station and a time. We tell you how much charging to expect, and where extra cars can go.",
                chips=[f"{len(c.S)} stations", "Hour-by-hour forecasts", "Open data"])
    st.info("**Project:** EV charging demand forecasting and recourse optimization using machine learning")
    a, b = st.columns(2)
    a.button("Check a station", type="primary", width="stretch", on_click=go, args=("Demand forecast",))
    b.button("See which stations need help", width="stretch", on_click=go, args=("Smart allocation",))
    section("How it works")
    for col, (n, t, d) in zip(st.columns(3), [("1", "Choose", "Pick a station, a date and a time."), ("2", "See the forecast", "Expected kWh and how busy it is."),
                                               ("3", "Plan the cars", "Send extra cars to free stations.")]):
        col.markdown(f"<div class='card'><div style='width:1.8rem;height:1.8rem;border-radius:50%;background:#4f46e5;color:#fff;display:flex;align-items:center;justify-content:center;font-weight:600;margin-bottom:.4rem'>{n}</div>"
                     f"<b>{t}</b><br><span class='muted'>{d}</span></div>", unsafe_allow_html=True)
    section("Example")
    st.caption(f"{c.DEF:%A %d %b %Y} · {fmt_h(c.DEF.hour)}")
    n = int(((c.FP.loc[c.DEF] - c.cap) > 0).sum())
    st.info(f"{n} stations may get more cars than their chargers can serve at this hour.")
