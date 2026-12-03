import streamlit as st
from src.ui import page_header, section

SEP_END = "2023-09-30 23:00"


def render(c, sel=None):
    M, R = c.M, c.R[["unmet_none", "unmet_forecast", "unmet_perfect"]].sum()
    b, t = c.BEST, c.TOP
    n = len(c.S)
    test_rows = n * 30 * 24
    train_rows = n * 153 * 24
    total_sep = float(c.A.loc[:SEP_END].sum().sum())
    pct = lambda v: 100 * v / total_sep
    base_usual = M[M.key == "base_usual"].iloc[0]
    base_last = M[M.key == "base_last"].iloc[0]
    DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    ml = c.CM[~c.CM.model.str.startswith("Baseline")].iloc[0]
    rule = c.CM[c.CM.model == "Baseline: same level as last week"].iloc[0]
    ck = c.CK.set_index("method")
    page_header("About this project", "EV charging demand forecasting and multi-station recourse optimization using machine learning")
    a, b2, c3, d = st.columns(4)
    a.markdown(f"<div class='card'><b>Dataset</b><ul style='padding-left:1.1rem;margin:.4rem 0 0'><li>Johannesburg EV charging data</li><li>{n} stations used (of 47), hourly</li><li>Train: Apr to Aug 2023</li><li>Test: Sep 2023 (never seen in training)</li></ul></div>", unsafe_allow_html=True)
    b2.markdown("<div class='card'><b>Technology</b><ul style='padding-left:1.1rem;margin:.4rem 0 0'><li>Python</li><li>pandas, NumPy, SciPy</li><li>scikit-learn</li><li>Streamlit and Plotly</li></ul></div>", unsafe_allow_html=True)
    c3.markdown("<div class='card'><b>Models</b><ul style='padding-left:1.1rem;margin:.4rem 0 0'><li>Simple rules (baselines)</li><li>Linear, Polynomial, Ridge, Lasso</li><li>Decision Tree, Random Forest</li><li>Gradient Boosting, Ensemble</li></ul></div>", unsafe_allow_html=True)
    d.markdown(f"<div class='card'><b>Accuracy</b><div style='font-size:1.8rem;font-weight:700;color:#ef4444'>±{b.MAE:.2f} kWh</div><ul style='padding-left:1.1rem;margin:.2rem 0 0'><li>{b.model}</li><li>WAPE {b.WAPE:.0f}%</li><li>R² {b.R2:.2f}</li></ul></div>", unsafe_allow_html=True)

    section("1. Introduction")
    st.markdown("Charging demand changes with the hour of the day, the day of the week and the season. Station operators need to know in advance when a station will be busy, so that extra cars can be sent to nearby stations that have free chargers.")
    st.markdown("This project builds a machine-learning system that forecasts the hourly charging demand of each station, and uses the forecasts to suggest how cars could be shared between busy and quiet stations.")
    st.markdown("**Objectives**\n- Forecast the charging demand (kWh) of any station, date and hour.\n- Compare machine-learning models with simple baseline rules.\n- Predict whether a station will have Low, Medium or High demand.\n- Group stations by their charging habits.\n- Find the stations that will be too full and suggest where their cars can go.\n- Present everything in an easy web application.")

    section("2. Data")
    st.markdown(f"The data is an hourly EV charging dataset of Johannesburg, South Africa, covering 1 April to 30 September 2023, with the station locations, the number of chargers and a distance table between stations.")
    st.markdown(f"- **Training data:** 1 April to 31 August 2023 (about {train_rows:,} station-hours).\n- **Testing data:** 1 to 30 September 2023 ({test_rows:,} station-hours), kept completely separate.\n- **Stations:** 47 in the file, of which 12 had no charging at all, so **{n}** are used.\n- **Chargers:** {int(c.nch.sum())} chargers in total, with a combined capacity of about {c.cap.sum():,.0f} kWh per hour.")
    st.markdown("**Cleaning:** time stamps were converted to date-times, stations with zero demand were removed, a complete hourly table was built for every station, and every clue uses only information from the past.")

    section("3. Methodology")
    st.markdown("**Clues (features):** station and number of chargers, hour of the day, weekday, weekend flag, the station's usual demand for that weekday and hour (from the training months only), demand at the same hour one and two weeks earlier, and the station's average over the last known week.")
    st.markdown("**Fair testing:** the data is split by time, not randomly. The usual demand is calculated from the training months, and for training rows it leaves the row's own value out. A validation month (August) is used to choose the polynomial degree and the Ridge and Lasso penalty. September is never used for training or tuning.")
    st.markdown("**Baselines:** always guess the average, use the usual demand for that station, weekday and hour, and repeat the same hour of last week.")
    st.markdown("**Models:** Simple and Multiple Linear Regression, Polynomial Regression, Ridge and Lasso, Decision Tree, Random Forest, Gradient Boosting, and a voting Ensemble. For planning, a separate **busy-case** Gradient Boosting model predicts the demand that is exceeded only 5% of the time, because average forecasts hide the spikes.")
    st.markdown("Forecasts look one week ahead, because they use the demand of the same hour one week earlier.")

    section("4. Results")
    st.markdown(f"The best machine-learning model is **{b.model}**. On {test_rows:,} station-hours of September its average error (MAE) is **{b.MAE:.2f} kWh**, MSE {b.MSE:.1f}, RMSE {b.RMSE:.2f}, R² {b.R2:.2f} and WAPE {b.WAPE:.0f}%. "
                f"The usual-demand baseline has an MAE of {base_usual.MAE:.2f} kWh and the 'same hour last week' baseline {base_last.MAE:.2f} kWh.")
    cols = M[["model", "MAE", "MSE", "RMSE", "R2", "WAPE"]].rename(columns={"model": "Model", "R2": "R²", "WAPE": "WAPE %"})
    st.dataframe(cols, hide_index=True, width="stretch")
    st.markdown(f"**Resource allocation test.** Over all {30 * 24} hours of September, using each station's capacity (chargers × power) and a 10 km limit, **{pct(R.unmet_none):.1f}%** of the demand ({R.unmet_none:.0f} of {total_sep:,.0f} kWh) could not be served at the station where it appeared. "
                f"Moving cars with our busy-case forecast left **{pct(R.unmet_forecast):.1f}%** ({100 * (1 - R.unmet_forecast / R.unmet_none):.0f}% fewer). Perfect knowledge of the real demand would leave {pct(R.unmet_perfect):.2f}% ({100 * (1 - R.unmet_perfect / R.unmet_none):.0f}% fewer).")
    st.markdown(f"**Busy level (classification).** The best learned classifier is **{ml.model}** with {ml.Accuracy * 100:.0f}% accuracy (F1 {ml.F1:.2f}); the rule 'same level as last week' scores {rule.Accuracy * 100:.0f}%.")
    st.markdown(f"**Station groups (clustering).** K-means gives a silhouette of {ck.loc['K-means', 'silhouette']:.2f} and EM {ck.loc['EM (Gaussian mixture)', 'silhouette']:.2f}. The two methods agree on the grouping with an adjusted Rand score of {ck.loc['Agreement (adjusted Rand)', 'silhouette']:.2f}.")
    st.caption("Lower MAE, MSE, RMSE and WAPE are better. Higher R² is better.")

    section("5. Demand patterns")
    st.markdown(f"- **Busiest hour of the day:** {c.H.hour[c.H.kwh.idxmax()]:.0f}:00 (about {c.H.kwh.max():.1f} kWh per station-hour).\n- **Quietest hour:** {c.H.hour[c.H.kwh.idxmin()]:.0f}:00 (about {c.H.kwh.min():.1f} kWh).\n"
                f"- **Busiest weekday:** {DAYS[int(c.W.kwh.idxmax())]}.\n- **Busiest station:** Station {int(c.T.loc[c.T.kwh.idxmax(), 'site_id'])}.")

    section("6. Resource allocation")
    st.markdown("For a chosen date and hour, the system forecasts every station and compares two numbers:\n- **Overflow** = forecast demand above the station's capacity.\n- **Spare** = capacity that is still free at the other stations.")
    st.markdown("A station is **too full** when its forecast does not fit in its capacity, and has **free chargers** when it uses well under its capacity. The extra kWh of a full station is moved to stations within the distance limit (10 km by default) that have spare capacity, using a small linear program that moves as much as possible and prefers the shortest trips. A safety margin can be added because forecasts are typically off by some kWh.")
    st.markdown("Each station is labelled **Quiet**, **Fairly busy** or **Very busy** by the share of its capacity that is used (35% and 75% limits). The data has no queue or timetable, so capacity (chargers × average power) is an assumption. Moves are suggestions only.")

    section("7. Limitations")
    st.markdown("- The model learned from five months (April to August 2023) and was tested on September only.\n- Capacity (chargers × average power) is an assumption, not measured queue data.\n- Weather, holidays and traffic are not in the data.\n- Forecasts look one week ahead and are per station, not per charger.\n- Demand levels changed from month to month, which lowers the test scores.\n- The data is from Johannesburg, South Africa.")
    section("8. Future work")
    st.markdown("- Train on a longer history and retrain regularly.\n- Add weather, public holidays and events.\n- Use charging data from Indian cities.\n- Plan with forecast uncertainty and real queue data.\n- Connect live station data.")
    section("9. Conclusion")
    st.markdown("The project shows that hourly charging demand can be forecast from past patterns and the calendar, and that the forecasts can support a practical decision: which stations will be too full and where their cars can go. "
                "Using last week's demand makes forecasts much better than using the calendar alone. The results are estimates, so operators should use them as guidance and not as exact counts.")
