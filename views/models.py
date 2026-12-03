import datetime as dt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from src.ui import insight, insight
from src import insights as read
from src.ui import AMBER, GREEN, INDIGO, PALETTE, RED, clean, page_header, section, stat

TEST_END = "2023-09-30 23:00"
NICE = {"usual": "usual demand", "lag168": "last week", "lag336": "two weeks ago", "level": "recent weekly level", "scaled": "usual x level",
        "weekend": "weekend", "charger_num": "chargers", "hs": "hour (sin)", "hc": "hour (cos)"}
EXPLAIN = {
    "Simple Linear Regression": "One clue only (last week's demand). Draws the best straight line through the dots.",
    "Multiple Linear Regression": "Many clues at once (last week, usual demand, weekend, hour...), each with its own weight.",
    "Polynomial Regression": "Lets the line bend, so curves like the evening peak can be followed. Too much bending overfits.",
    "Ridge and Lasso": "Multiple regression with a penalty that keeps the weights small. Ridge shrinks them, Lasso can push useless ones to exactly zero.",
    "Decision Tree": "Asks yes/no questions (is it 6 PM? was last week busy?) and ends with a number.",
    "Random Forest": "Many decision trees, averaged. Good at patterns like 'busy on weekday evenings'.",
    "Gradient Boosting": "Trees built one after another, each fixing the mistakes of the previous ones.",
    "Ensemble (voting)": "Several different models vote, and the average is the forecast.",
    "Busy-case model": "Gradient Boosting trained for the 95th percentile (demand exceeded only 5% of the time). Used for planning.",
    "Simple rules (baselines)": "No learning. 'Same hour last week', 'usual demand', 'always the average'. A model must beat these to be worth using.",
}


def render(c, sel=None):
    page_header("Models", "Regression models compared with simple rules on September, a month none of them saw during training.")
    b, t = c.BEST, c.TOP
    a1, a2 = st.columns(2, gap="large")
    a1.markdown(f"<div class='card'><span class='muted'>Best machine-learning model</span><h3>{b.model}</h3>MAE {b.MAE:.2f} · MSE {b.MSE:.1f} · RMSE {b.RMSE:.2f} · R² {b.R2:.2f}</div>", unsafe_allow_html=True)
    a2.markdown(f"<div class='card'><span class='muted'>Most accurate overall</span><h3>{t.model}</h3>MAE {t.MAE:.2f} · MSE {t.MSE:.1f} · RMSE {t.RMSE:.2f} · R² {t.R2:.2f}</div>", unsafe_allow_html=True)
    st.markdown(f"<div class='note' style='border-left-color:#4f46e5;background:#eef2ff'><b>Summary:</b> {b.model} gives the lowest error among the learned models (MAE {b.MAE:.2f} kWh). The simple rules in the table are comparison baselines, and the busy-case model is used for station-to-station planning.</div>", unsafe_allow_html=True)
    section("One model in detail")
    pick = st.selectbox("Model", list(c.names), index=list(c.names).index(b.key), format_func=c.names.get, key="mp")
    row = c.M[c.M.key == pick].iloc[0]
    for col, (lab, val) in zip(st.columns(6), [("MAE", f"{row.MAE:.2f}"), ("MSE", f"{row.MSE:.1f}"), ("RMSE", f"{row.RMSE:.2f}"),
                                              ("R²", f"{row.R2:.2f}"), ("WAPE", f"{row.WAPE:.0f}%"), ("Bias", f"{row.Bias:+.2f}")]):
        stat(col, lab, val)
    section("All models")
    M = c.M.copy()
    M["Type"] = M.model.str.startswith("Baseline").map({True: "Simple rule", False: "Machine learning"})
    M["Best"] = ""
    M.loc[M.key == b.key, "Best"] = "best ML"
    M.loc[M.key == t.key, "Best"] = "best overall"
    show = ["Best", "model", "Type", "MAE", "MSE", "RMSE", "R2", "WAPE", "MAPE", "MedAE", "Bias"]
    st.dataframe(M[show].rename(columns={"model": "Model", "R2": "R²", "WAPE": "WAPE %", "MAPE": "MAPE %"}), hide_index=True, width="stretch")
    st.caption("MAE = average mistake in kWh. MSE = average of squared mistakes (big mistakes count a lot). RMSE = square root of MSE. R² = how much of the ups and downs is explained (1 is perfect). "
               "WAPE = total error as a % of total demand. MAPE = average % error (hours with real demand). MedAE = middle mistake. Bias = average over-forecast (+) or under-forecast (−).")
    metric = st.radio("Show metric", ["MAE", "MSE", "RMSE", "R2", "WAPE", "MAPE", "MedAE"], horizontal=True, key="mt")
    hint = "longer is better" if metric == "R2" else "shorter is better"
    fig = px.bar(M.sort_values(metric, ascending=(metric != "R2")), x=metric, y="model", color="Type", orientation="h",
                 color_discrete_map={"Simple rule": "#c7cbe0", "Machine learning": INDIGO}, title=f"{metric} of every model ({hint})")
    st.plotly_chart(clean(fig.update_yaxes(autorange="reversed", title="").update_layout(legend=dict(orientation="h", y=-.12)), 560), width="stretch")
    insight(*read.reg_metric(M, metric))

    section("Regression lab")
    tt = c.P[c.P.timestamp <= TEST_END]
    t1, t2, t3, t4 = st.tabs(["1. Simple", "2. Multiple", "3. Polynomial", "4. Regularization"])
    with t1:
        smp = tt.sample(3000, random_state=3)
        slope, icpt = np.polyfit(tt.base_last, tt.slr_lag, 1)
        fig = px.scatter(smp, x="base_last", y="actual", opacity=.25, labels={"base_last": "Last week's demand (kWh)", "actual": "Real demand (kWh)"}, color_discrete_sequence=[INDIGO])
        xs = np.array([0, float(smp.base_last.max())])
        fig.add_scatter(x=xs, y=slope * xs + icpt, mode="lines", name="Fitted line", line=dict(color=RED, width=3))
        st.plotly_chart(clean(fig.update_layout(showlegend=False), 380), width="stretch")
        r_ = c.M[c.M.key == "slr_lag"].iloc[0]
        r = c.M[c.M.key == "slr_lag"].iloc[0]
        st.markdown(f"**Fitted line:** demand ≈ **{slope:.2f} × last week + {icpt:.2f}**. Error MAE {r.MAE:.2f} kWh, R² {r.R2:.2f}. One clue gives a decent forecast, but many dots sit far from the line.")
        insight(*read.reg_simple(slope, icpt, r.R2, r.MAE))
    with t2:
        co = c.RC[c.RC.model.str.startswith("Multiple")].assign(feature=lambda d: d.feature.map(NICE))
        st.plotly_chart(clean(px.bar(co.sort_values("coef"), x="coef", y="feature", orientation="h", title="Weight of each clue (all clues scaled to the same size)", labels={"coef": "Weight", "feature": ""}, color_discrete_sequence=[INDIGO]), 380), width="stretch")
        insight(*read.reg_multi(co))
        r = c.M[c.M.key == "lr_lag"].iloc[0]
        st.markdown(f"Using many clues together: MAE **{r.MAE:.2f}**, R² **{r.R2:.2f}**, better than the single-clue line. A bigger bar means that clue moves the forecast more.")
    with t3:
        pdg = c.PD.melt(id_vars="degree", var_name="data", value_name="MAE")
        pdg["data"] = pdg.data.map({"train_MAE": "Training (Apr-Jul)", "val_MAE": "Validation (Aug)", "test_MAE": "Test (Sep)"})
        best = int(c.PD.loc[c.PD.val_MAE.idxmin(), "degree"])
        fig = px.line(pdg, x="degree", y="MAE", color="data", markers=True, title="Error for different curve shapes (degree 1 = straight line)", color_discrete_sequence=[GREEN, AMBER, INDIGO])
        st.plotly_chart(clean(fig.update_layout(xaxis=dict(dtick=1), legend=dict(orientation="h", y=-.2)), 380), width="stretch")
        insight(*read.reg_poly(c.PD))
        st.markdown(f"The degree is chosen on **August** (validation), not on the test month. Best: **degree {best}**. Training error keeps falling with higher degree, but validation error stops improving or rises. That gap is **overfitting**.")
    with t4:
        ra = c.RA
        a, b2 = st.columns(2, gap="large")
        a.plotly_chart(clean(px.line(ra, x="alpha", y="val_MAE", color="model", markers=True, log_x=True, title="Validation error (August) for each penalty strength", labels={"val_MAE": "MAE", "alpha": "Penalty strength (alpha)"}, color_discrete_sequence=[INDIGO, AMBER]).update_layout(legend=dict(orientation="h", y=-.25)), 380), width="stretch")
        b2.plotly_chart(clean(px.line(ra[ra.model == "Lasso"], x="alpha", y="nonzero", markers=True, log_x=True, title="Lasso: clues still used (out of 9)", labels={"nonzero": "Clues kept", "alpha": "Penalty strength (alpha)"}, color_discrete_sequence=[RED]), 380), width="stretch")
        insight(*read.reg_reg(ra, c.RC, NICE))
        cf = c.RC.assign(feature=lambda d: d.feature.map(NICE))
        st.plotly_chart(clean(px.bar(cf, x="feature", y="coef", color="model", barmode="group", title="Clue weights: no penalty vs Ridge vs Lasso", labels={"coef": "Weight", "feature": ""}, color_discrete_sequence=[INDIGO, AMBER, GREEN]).update_layout(legend=dict(orientation="h", y=-.3)), 400), width="stretch")
        insight(*read.reg_coefs(cf))
        st.markdown("Ridge shrinks every weight a little. Lasso can push weights of unhelpful clues to exactly zero, so it also **selects** the important clues. The penalty strength is chosen on August.")

    section("Compare models with real demand")
    c1, c2, c3 = st.columns(3)
    sites = list(c.S.site_id)
    top = int(c.T.loc[c.T.kwh.idxmax(), "site_id"])
    sid = c1.selectbox("Station", sites, index=sites.index(top), format_func=lambda i: f"Station {i}", key="ms")
    day = c2.date_input("Week starting", dt.date(2023, 9, 18), min_value=dt.date(2023, 9, 1), max_value=dt.date(2023, 9, 24), key="md")
    keys = c3.multiselect("Models", list(c.names), default=[b.key, t.key], format_func=c.names.get, key="mm")
    sub = c.P[(c.P.site_id == sid) & (c.P.timestamp >= pd.Timestamp(day)) & (c.P.timestamp < pd.Timestamp(day) + pd.Timedelta(days=7))].set_index("timestamp")
    fig = go.Figure()
    fig.add_scatter(x=sub.index, y=sub.actual, name="Real demand", line=dict(color="#1f2937", width=2.5))
    for k, col in zip(keys, PALETTE):
        fig.add_scatter(x=sub.index, y=sub[k], name=c.names[k], line=dict(color=col, dash="dot", width=2))
    fig.update_layout(yaxis_title="kWh per hour", legend=dict(orientation="h", y=1.15))
    st.plotly_chart(clean(fig, 400), width="stretch")
    insight(*read.reg_week(sub, keys, c.names))
    section("How close is one model?")
    mk = st.selectbox("Model", list(c.names), index=list(c.names).index(b.key), format_func=c.names.get, key="mk")
    s1, s2 = st.columns(2, gap="large")
    smp = tt.sample(4000, random_state=1)
    fs = px.scatter(smp, x="actual", y=mk, opacity=.3, title="Predicted vs real (each dot is one station-hour)", labels={"actual": "Real kWh", mk: "Predicted kWh"}, color_discrete_sequence=[INDIGO])
    mx = float(smp.actual.max())
    fs.add_scatter(x=[0, mx], y=[0, mx], mode="lines", line=dict(color=RED, dash="dash"), name="Perfect forecast")
    s1.plotly_chart(clean(fs.update_layout(showlegend=False), 400), width="stretch")
    insight(*read.reg_scatter(tt, mk, c.names[mk]), col=s1)
    eh = (tt[mk] - tt.actual).abs().groupby(tt.timestamp.dt.hour).mean().reset_index()
    eh.columns = ["hour", "MAE"]
    s2.plotly_chart(clean(px.bar(eh, x="hour", y="MAE", title="Average mistake by hour of day", labels={"MAE": "kWh", "hour": "Hour"}, color_discrete_sequence=[AMBER]), 400), width="stretch")
    insight(*read.reg_hours(eh, c.names[mk]), col=s2)
    with st.expander("How each model works, in simple words"):
        for name, text in EXPLAIN.items():
            st.markdown(f"**{name}:** {text}")
