import streamlit as st
from src.assistant import answer
from src.ui import page_header

SUGGEST = ["Which stations are free at 8 PM on 5 Oct?", "Predict demand for station 11 tomorrow at 6 PM", "Best time to charge at station 3",
           "Compare station 3 and 11 at 6 PM", "Where can cars from station 11 go?", "What is the best model?"]
GREETING = "Hello! I'm the AI bot of this project. Ask me which stations are free, to predict a station's demand, where cars can go, or about the models."


def render(c, sel=None):
    page_header("AI bot", "Ask about free stations, demand predictions, the planner, the models or the project. It answers from this project's own data.", chips=["Works offline", "Uses forecasts, not live data"])
    if "chat" not in st.session_state:
        st.session_state.chat = [{"role": "assistant", "content": GREETING}]
    cols = st.columns(3)
    for i, q in enumerate(SUGGEST):
        if cols[i % 3].button(q, key=f"sg{i}", width="stretch"):
            st.session_state.pending = q
    for m in st.session_state.chat:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
    q = st.chat_input("Ask me anything about the stations...") or st.session_state.pop("pending", None)
    if q:
        st.session_state.chat += [{"role": "user", "content": q}, {"role": "assistant", "content": answer(q, c)}]
        st.rerun()
