"""Loads the CSV files in data/ once and prepares the tables every page needs."""
from pathlib import Path
from types import SimpleNamespace
import pandas as pd
import streamlit as st

DATA = Path(__file__).resolve().parent.parent / "data"


@st.cache_resource(show_spinner="Loading data...")
def get_ctx():
    rd = lambda name, **kw: pd.read_csv(DATA / name, **kw)
    P, S, M = rd("predictions.csv", parse_dates=["timestamp"]), rd("stations.csv"), rd("metrics.csv")
    c = SimpleNamespace(P=P, S=S, M=M, D=rd("distance.csv", index_col=0).values, R=rd("recourse_test.csv"),
                        H=rd("by_hour.csv"), W=rd("by_weekday.csv"), T=rd("by_station.csv"),
                        HD=rd("by_hour_dow.csv"), WK=rd("by_week.csv", parse_dates=["week"]),
                        PD=rd("poly_degree.csv"), RA=rd("reg_alpha.csv"), RC=rd("reg_coefs.csv"),
                        CM=rd("cls_metrics.csv"), CC=rd("cls_confusion.csv"), CD=rd("cls_dist.csv"), PV=rd("pca_var.csv"), PP=rd("pca_points.csv"), SC=rd("svm_pca_curve.csv"),
                        CL=rd("clusters.csv"), CS=rd("cluster_scores.csv"), CK=rd("cluster_compare.csv"), CP=rd("cluster_profiles.csv"))
    c.cap = S.capacity.values
    c.names = dict(zip(M.key, M.model))
    c.BEST = M[~M.model.str.startswith("Baseline")].iloc[0]        # best machine-learning model
    c.TOP = M.iloc[0]                                               # best of everything (a simple rule)
    pivot = lambda col: P.pivot(index="timestamp", columns="site_id", values=col)
    c.F, c.A, c.FP, c.LAST = pivot(c.BEST.key), pivot("actual"), pivot("hgb_q95"), pivot("base_last")
    c.DEF = (c.FP - c.cap).clip(lower=0).sum(axis=1).idxmax()       # a busy hour, used as the default
    c.first, c.last = c.F.index.min().date(), c.F.index.max().date()
    c.nch, c.capS = S.set_index("site_id").charger_num, S.set_index("site_id").capacity
    return c
