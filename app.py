"""EV Charging Planner. Run locally:  streamlit run app.py"""
import streamlit as st

st.set_page_config(page_title="EV Charging Planner", page_icon="⚡", layout="wide")

from src.data import get_ctx                    # noqa: E402  (must come after set_page_config)
from src.ui import inject_css, svg              # noqa: E402
from views import about, assistant_page, forecast, home, insights, models_hub, planner, station_map, stations   # noqa: E402

inject_css()
ctx = get_ctx()
PAGES = {"Home": home, "Charging data": insights, "Demand forecast": forecast, "Forecast accuracy": models_hub,
         "Compare stations": stations, "Smart allocation": planner, "Station map": station_map,
         "About project": about, "AI bot": assistant_page}
MENU = [("Overview", [("Home", "home"), ("Charging data", "database")]),
        ("Predict", [("Demand forecast", "show_chart"), ("Forecast accuracy", "gps_fixed")]),
        ("Stations", [("Compare stations", "compare_arrows"), ("Smart allocation", "tune"), ("Station map", "location_on")]),
        ("More", [("About project", "info"), ("AI bot", "smart_toy")])]
st.session_state.setdefault("page", "Home")


def go(name):
    st.session_state.page = name


with st.sidebar:
    st.markdown(f"<div class='logo'>{svg('logo')}<div><b>EV Smart Charging</b><small>Know demand before it happens</small></div></div>", unsafe_allow_html=True)
    for head, items in MENU:
        st.markdown(f"<div class='nav-h'>{head}</div>", unsafe_allow_html=True)
        for name, icon in items:
            label = name + ("  ·  Bonus" if name == "AI bot" else "")
            st.button(label, key=f"nav_{name}", icon=f":material/{icon}:", width="stretch",
                      type="primary" if st.session_state.page == name else "secondary", on_click=go, args=(name,))
PAGES[st.session_state.page].render(ctx, None)
