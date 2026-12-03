import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from src.ui import insight, insight
from src import insights as read
from src.ui import AMBER, GREEN, INDIGO, RED, clean, page_header, section, stat

LEVEL_COLORS = {"Low": GREEN, "Medium": AMBER, "High": RED}


def render(c, sel=None):
    page_header("Busy level", "Instead of the exact kWh, can we predict whether a station will have Low, Medium or High demand? This is a classification problem.")
    st.markdown("<div class='card'><b>The three levels</b> (share of the station's charging capacity used in that hour)<br>"
                f"<i class='dot' style='background:{GREEN}'></i>Low: under 10% &nbsp;&nbsp; <i class='dot' style='background:{AMBER}'></i>Medium: 10% to 30% &nbsp;&nbsp; <i class='dot' style='background:{RED}'></i>High: above 30%</div>", unsafe_allow_html=True)
    CM = c.CM
    ml = CM[~CM.model.str.startswith("Baseline")].iloc[0]
    base = CM[CM.model == "Baseline: same level as last week"].iloc[0]
    k = st.columns(4)
    stat(k[0], "Best classifier", ml.model)
    stat(k[1], "Its accuracy", f"{ml.Accuracy * 100:.0f}%")
    stat(k[2], "Its F1 score", f"{ml.F1:.2f}")
    stat(k[3], "Simple rule (last week's level)", f"{base.Accuracy * 100:.0f}%")
    st.markdown(f"<div class='note' style='border-left-color:#4f46e5;background:#eef2ff'><b>Summary:</b> {ml.model} is the best learned classifier ({ml.Accuracy * 100:.0f}% accuracy). Logistic Regression and Naive Bayes are simpler models and score lower. The rule 'same level as last week' is shown as a comparison.</div>", unsafe_allow_html=True)
    section("All classifiers")
    T = CM.copy()
    T["Type"] = T.model.str.startswith("Baseline").map({True: "Simple rule", False: "Machine learning"})
    st.dataframe(T[["model", "Type", "Accuracy", "Precision", "Recall", "F1", "F1_weighted"]].rename(columns={"model": "Model", "F1_weighted": "F1 (weighted)"}), hide_index=True, width="stretch")
    st.caption("Accuracy = share of hours classified correctly. Precision = when it says a level, how often it is right. Recall = how many real cases of that level it finds. F1 = balance of precision and recall (averaged over the three levels). "
               "Tested on 8,000 random station-hours of September.")
    metric = st.radio("Show metric", ["Accuracy", "Precision", "Recall", "F1"], horizontal=True, key="cmt")
    st.plotly_chart(clean(px.bar(T.sort_values(metric), x=metric, y="model", color="Type", orientation="h", color_discrete_map={"Simple rule": "#c7cbe0", "Machine learning": INDIGO}).update_yaxes(title="").update_layout(legend=dict(orientation="h", y=-.15)), 420), width="stretch")
    insight(*read.cls_metric(T, metric))

    section("Confusion matrix")
    pick = st.selectbox("Classifier", list(CM.model), key="cmp_model")
    cc = c.CC[c.CC.model == pick].pivot(index="actual", columns="predicted", values="count").loc[["Low", "Medium", "High"], ["Low", "Medium", "High"]]
    st.plotly_chart(clean(px.imshow(cc, text_auto=True, color_continuous_scale="Purples", labels=dict(x="Predicted level", y="Real level", color="Hours"), title=f"{pick}: real level (rows) vs predicted level (columns)"), 400), width="stretch")
    insight(*read.cls_conf(cc, pick))
    st.caption("Numbers on the diagonal are correct predictions. Everything else is a mistake.")

    section("SVM with PCA and without PCA")
    sv = CM.set_index("model")
    a, b = st.columns(2)
    stat(a, "SVM without PCA (9 clues)", f"{sv.loc['SVM (without PCA)', 'Accuracy'] * 100:.1f}%")
    stat(b, "SVM with PCA (5 components)", f"{sv.loc['SVM (with PCA)', 'Accuracy'] * 100:.1f}%")
    st.markdown("**PCA** squeezes the 9 clues into a few new 'components' that keep most of the information. It makes the model simpler and faster, and sometimes slightly less accurate.")
    p1, p2 = st.columns(2, gap="large")
    pv = c.PV
    fig = go.Figure()
    fig.add_bar(x=pv.component, y=pv.ratio, name="Each component", marker_color=INDIGO)
    fig.add_scatter(x=pv.component, y=pv.cumulative, name="Cumulative", mode="lines+markers", line=dict(color=AMBER))
    p1.plotly_chart(clean(fig.update_layout(title="How much information each component keeps", xaxis=dict(title="Component", dtick=1), yaxis=dict(title="Share of variation", tickformat=".0%"), legend=dict(orientation="h", y=-.25)), 380), width="stretch")
    insight(*read.cls_pcavar(c.PV), col=p1)
    p2.plotly_chart(clean(px.scatter(c.PP, x="pc1", y="pc2", color="level", opacity=.55, color_discrete_map=LEVEL_COLORS, title="First two components (each dot is one station-hour)", labels={"pc1": "Component 1", "pc2": "Component 2"}).update_layout(legend=dict(orientation="h", y=-.25)), 380), width="stretch")
    insight(*read.cls_pcapts(c.PP), col=p2)
    sc = c.SC.assign(label=lambda d: d.components.astype(int).astype(str))
    st.plotly_chart(clean(px.line(sc, x="components", y="Accuracy", markers=True, title="SVM accuracy for different numbers of PCA components (9 = no PCA)", labels={"components": "Number of components"}, color_discrete_sequence=[INDIGO]).update_layout(yaxis=dict(tickformat=".0%")), 340), width="stretch")
    insight(*read.cls_curve(c.SC))
    section("How the levels are spread")
    d = c.CD.melt(id_vars="level", var_name="set", value_name="share").assign(set=lambda x: x.set.map({"train": "Training (Apr-Aug)", "test": "Test (Sep)"}))
    st.plotly_chart(clean(px.bar(d, x="level", y="share", color="set", barmode="group", color_discrete_sequence=[INDIGO, AMBER], labels={"share": "Share of hours", "level": ""}).update_layout(yaxis=dict(tickformat=".0%")), 320), width="stretch")
    insight(*read.cls_dist(c.CD))
    st.caption("September had more Medium and High hours than the training months. That shift is one reason the models lose accuracy.")
