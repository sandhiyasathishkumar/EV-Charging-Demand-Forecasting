import plotly.graph_objects as go
import plotly.express as px
import streamlit as st
from src.ui import insight, insight
from src import insights as read
from src.ui import AMBER, GREEN, INDIGO, clean, page_header, section, stat

GCOL = [INDIGO, AMBER, GREEN]


def _map(c, labels, title):
    S = c.S
    fig = go.Figure(go.Scattermap(lat=S.latitude, lon=S.longitude, mode="markers", marker=dict(size=15, color=[GCOL[int(v)] for v in labels]),
                                  text=[f"Station {i}<br>Group {int(v) + 1}" for i, v in zip(S.site_id, labels)], hovertemplate="%{text}<extra></extra>"))
    fig.update_layout(map=dict(style="carto-positron", zoom=9.2, center=dict(lat=float(S.latitude.mean()), lon=float(S.longitude.mean()))), margin=dict(t=0, b=0, l=0, r=0), height=380)
    st.markdown(f"**{title}**")
    st.plotly_chart(fig, width="stretch")


def render(c, sel=None):
    page_header("Station groups", "Without any labels, can the stations be grouped by their charging habits? Two clustering methods, K-means and EM, are compared.")
    ck = c.CK.set_index("method")
    k = st.columns(4)
    stat(k[0], "Groups", 3)
    stat(k[1], "K-means silhouette", f"{ck.loc['K-means', 'silhouette']:.2f}")
    stat(k[2], "EM silhouette", f"{ck.loc['EM (Gaussian mixture)', 'silhouette']:.2f}")
    stat(k[3], "Methods agree (adj. Rand)", f"{ck.loc['Agreement (adjusted Rand)', 'silhouette']:.2f}")
    st.markdown("<div class='note'>Each station is described by its average demand, the share of charging at night, morning, afternoon and evening, how different weekends are, and how much it varies. "
                "Groups are numbered from lowest to highest average demand.</div>", unsafe_allow_html=True)
    section("K-means vs EM")
    a, b = st.columns(2, gap="large")
    a.markdown("**K-means** gives every station to exactly one group (the nearest group centre). It works best with round, similar-sized groups.")
    b.markdown("**EM (Gaussian mixture)** gives every station a probability for each group, so borderline stations are visible. It allows groups of different shapes and sizes.")
    CL = c.CL
    m1, m2 = st.columns(2, gap="large")
    with m1:
        _map(c, CL.kmeans, "K-means groups")
    with m2:
        _map(c, CL.em, "EM groups")
    insight(*read.grp_maps(CL))
    s1, s2 = st.columns(2, gap="large")
    for col, lab, ttl in [(s1, "kmeans", "K-means (2D view of the stations)"), (s2, "em", "EM (2D view of the stations)")]:
        d = CL.assign(group=(CL[lab] + 1).map(lambda v: f"Group {v}"))
        col.plotly_chart(clean(px.scatter(d, x="pc1", y="pc2", color="group", text="site_id", color_discrete_sequence=GCOL, title=ttl, labels={"pc1": "Component 1", "pc2": "Component 2"}).update_traces(textposition="top center", marker=dict(size=11)).update_layout(legend=dict(orientation="h", y=-.2)), 400), width="stretch")
    insight(*read.grp_scatter(CL))
    section("What does each group look like?")
    method = st.radio("Method", ["K-means", "EM (Gaussian mixture)"], horizontal=True, key="gm")
    P = c.CP[c.CP.method == method].assign(group=lambda d: "Group " + (d.cluster + 1).astype(str) + " (" + d.stations.astype(str) + " stations)")
    st.plotly_chart(clean(px.line(P, x="hour", y="kwh", color="group", color_discrete_sequence=GCOL, markers=True, title="Average charging through the day", labels={"kwh": "Average kWh per hour", "hour": "Hour of day"}).update_layout(legend=dict(orientation="h", y=-.2)), 400), width="stretch")
    insight(*read.grp_profile(P))
    section("Choosing the number of groups")
    sc = c.CS
    q1, q2, q3 = st.columns(3, gap="large")
    q1.plotly_chart(clean(px.line(sc, x="k", y="kmeans_inertia", markers=True, title="K-means: elbow", labels={"kmeans_inertia": "Inertia", "k": "Groups"}, color_discrete_sequence=[INDIGO]), 320), width="stretch")
    q2.plotly_chart(clean(px.line(sc, x="k", y="em_bic", markers=True, title="EM: BIC (lower is better)", labels={"em_bic": "BIC", "k": "Groups"}, color_discrete_sequence=[AMBER]), 320), width="stretch")
    q3.plotly_chart(clean(px.line(sc.melt(id_vars="k", value_vars=["kmeans_silhouette", "em_silhouette"], var_name="method", value_name="silhouette").assign(method=lambda d: d.method.map({"kmeans_silhouette": "K-means", "em_silhouette": "EM"})), x="k", y="silhouette", color="method", markers=True, title="Silhouette (higher is better)", color_discrete_sequence=[INDIGO, AMBER]).update_layout(legend=dict(orientation="h", y=-.3)), 320), width="stretch")
    insight(*read.grp_k(sc))
    st.caption("We use 3 groups to keep the story simple. Silhouette tells how clearly separated the groups are (1 is perfect).")
    section("Station table")
    t = CL[["site_id", "mean_kwh", "evening_share", "weekend_ratio", "kmeans", "em", "em_confidence"]].assign(kmeans=lambda d: d.kmeans + 1, em=lambda d: d.em + 1)
    st.dataframe(t.rename(columns={"site_id": "Station", "mean_kwh": "Average kWh/h", "evening_share": "Evening share", "weekend_ratio": "Weekend / weekday", "kmeans": "K-means group", "em": "EM group", "em_confidence": "EM confidence"}), hide_index=True, width="stretch")
    st.caption("EM confidence close to 1 means the station clearly belongs to one group. A lower value means it sits between groups.")
