"""Station map (optionally with arrows showing where cars are sent)."""
import math
import plotly.graph_objects as go
from src.ui import AMBER, INK


def station_map(c, colors, hover, highlight=None, moves=None, height=480):
    S = c.S
    fig = go.Figure()
    for i, j, kwh in (moves or []):
        fig.add_trace(go.Scattermap(lat=[S.latitude[i], S.latitude[j]], lon=[S.longitude[i], S.longitude[j]], mode="lines",
                                    line=dict(width=max(3, min(9, kwh / 2)), color=AMBER), hoverinfo="skip", showlegend=False))
    sizes = [20 if s == highlight else 13 for s in S.site_id]
    fig.add_trace(go.Scattermap(lat=S.latitude, lon=S.longitude, mode="markers", showlegend=False,
                                marker=dict(size=sizes, color=colors), text=hover, hovertemplate="%{text}<extra></extra>"))
    if highlight is not None:
        r = S[S.site_id == highlight].iloc[0]
        fig.add_trace(go.Scattermap(lat=[r.latitude], lon=[r.longitude], mode="markers", showlegend=False, hoverinfo="skip",
                                    marker=dict(size=30, color=INK, opacity=.25)))
    span = max(S.longitude.max() - S.longitude.min(), (S.latitude.max() - S.latitude.min()) * 1.4, 0.02) * 1.35
    zoom = max(3, min(14, math.log2(360 * 900 / (512 * span)) - .3))
    fig.update_layout(map=dict(style="carto-positron", zoom=zoom, center=dict(lat=float(S.latitude.mean()), lon=float(S.longitude.mean()))),
                      margin=dict(t=0, b=0, l=0, r=0), height=height, paper_bgcolor="rgba(0,0,0,0)")
    return fig
