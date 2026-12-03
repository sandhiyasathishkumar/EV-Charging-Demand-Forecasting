import streamlit as st
from src import ui
from views import classify, groups, models


def render(c, sel=None):
    ui.page_header("Forecast accuracy", "Compare forecasting models, predict how busy a station will be, and group stations by their habits.")
    t1, t2, t3 = st.tabs(["Regression", "Busy level", "Station groups"])
    ui._quiet[0] = True
    try:
        with t1:
            models.render(c)
        with t2:
            classify.render(c)
        with t3:
            groups.render(c)
    finally:
        ui._quiet[0] = False
