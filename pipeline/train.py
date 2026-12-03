"""Run from the project root:  python pipeline/train.py
Needs data/raw/EV_dataset.xlsx. Creates the CSV files in data/ that the app reads."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.core import plan_moves, apply_plan

XLSX, OUT, MAX_KM = ROOT / "data/raw/EV_dataset.xlsx", ROOT / "data", 10.0
SPLIT, TEST_END, LAST = pd.Timestamp("2023-09-01"), pd.Timestamp("2023-09-30 23:00"), pd.Timestamp("2023-10-07 23:00")
OUT.mkdir(exist_ok=True)

# ---- 1. load + keep stations that really charged (12 of 47 have zero demand all period)
m = pd.read_excel(XLSX, sheet_name="master_demand")
sites = pd.read_excel(XLSX, sheet_name="sites")
dist = pd.read_excel(XLSX, sheet_name="distance", index_col=0)
dist.columns = dist.columns.astype(int)
tot = m.groupby("site_id").charging_demand_kwh.sum()
active = sorted(tot[tot > 0].index)
sites = sites[sites.site_id.isin(active)].sort_values("site_id").copy()
sites["capacity"] = sites.charger_num * sites.avg_power          # kWh one station can serve per hour
sites[["site_id", "latitude", "longitude", "charger_num", "capacity"]].to_csv(f"{OUT}/stations.csv", index=False)
dist.loc[active, active].to_csv(f"{OUT}/distance.csv")
D = dist.loc[active, active].values
cap = sites.capacity.values

# ---- 2. features (only past information: time, station, usual level from TRAIN months, same hour last week)
hours = pd.date_range("2023-04-01", LAST, freq="h")
g = pd.MultiIndex.from_product([active, hours], names=["site_id", "timestamp"]).to_frame(index=False)
g = g.merge(m[["site_id", "timestamp", "charging_demand_kwh"]], how="left", on=["site_id", "timestamp"])
g = g.merge(sites[["site_id", "charger_num"]], on="site_id").rename(columns={"charging_demand_kwh": "actual"})
g = g.sort_values(["site_id", "timestamp"]).reset_index(drop=True)
g["hour"], g["dow"] = g.timestamp.dt.hour, g.timestamp.dt.dayofweek
g["weekend"] = (g.dow >= 5).astype(int)
g["hs"], g["hc"] = np.sin(2 * np.pi * g.hour / 24), np.cos(2 * np.pi * g.hour / 24)   # hour of day as a circle (23:00 is next to 00:00)
g["lag168"] = g.groupby("site_id").actual.shift(168)             # same hour, one week earlier
g["lag336"] = g.groupby("site_id").actual.shift(336)             # same hour, two weeks earlier
g["level"] = g.groupby("site_id").actual.transform(lambda x: x.rolling(168).mean().shift(168))   # station's average over the last known week
train = g[g.timestamp < SPLIT]
grp = train.groupby(["site_id", "dow", "hour"]).actual
g = g.merge(grp.agg(["sum", "count"]).reset_index(), how="left")
g["usual"] = g["sum"] / g["count"]
intrain = g.timestamp < SPLIT                                     # train rows: leave their own value out (no self-peeking)
g.loc[intrain, "usual"] = (g["sum"] - g.actual)[intrain] / (g["count"] - 1)[intrain]
g = g.merge(train.groupby("site_id").actual.mean().rename("site_mean").reset_index(), how="left")
g["scaled"] = g.usual * g.level / g.site_mean.clip(lower=0.1)    # usual daily pattern, adjusted to the recent level
tr, te = g[g.timestamp < SPLIT], g[g.timestamp >= SPLIT].copy()   # time-based split: Apr-Aug train, Sep test
tr_l = tr.dropna(subset=["lag168", "lag336", "level"])
LAG = ["site_id", "charger_num", "hour", "dow", "weekend", "usual", "site_mean", "lag168", "lag336", "level", "scaled"]
NOLAG = [c for c in LAG if c not in ("lag168", "lag336", "level", "scaled")]
rf = lambda: RandomForestRegressor(n_estimators=100, max_depth=14, min_samples_leaf=10, n_jobs=-1, random_state=42)

# ---- 3. models
te["rf_lag"] = rf().fit(tr_l[LAG], tr_l.actual).predict(te[LAG])
te["rf_nolag"] = rf().fit(tr[NOLAG], tr.actual).predict(te[NOLAG])
te["hgb_lag"] = HistGradientBoostingRegressor(random_state=42).fit(tr_l[LAG], tr_l.actual).predict(te[LAG])
te["dt_lag"] = DecisionTreeRegressor(max_depth=10, min_samples_leaf=20, random_state=42).fit(tr_l[LAG], tr_l.actual).predict(te[LAG])
# "busy-case" forecast: demand that is only exceeded 5% of the time. Used for planning, because average forecasts hide the spikes
te["hgb_q95"] = HistGradientBoostingRegressor(loss="quantile", quantile=0.95, random_state=42).fit(tr_l[LAG], tr_l.actual).predict(te[LAG]).clip(0)

# ---- 3b. more regression models: simple, multiple, polynomial, ridge / lasso, ensemble
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import Ridge, Lasso
from sklearn.ensemble import VotingRegressor
MLR = ["usual", "lag168", "lag336", "level", "scaled", "weekend", "charger_num", "hs", "hc"]
POLY = ["hs", "hc", "lag168", "usual", "level"]
tt = te[te.timestamp <= TEST_END]
trn, val = tr_l[tr_l.timestamp < "2023-08-01"], tr_l[tr_l.timestamp >= "2023-08-01"]    # Apr-Jul learn, August checks the settings
mae = lambda a, b: float(np.mean(np.abs(np.asarray(a) - np.asarray(b))))
sp = lambda est: make_pipeline(StandardScaler(), est)
te["slr_lag"] = LinearRegression().fit(tr_l[["lag168"]], tr_l.actual).predict(te[["lag168"]])               # simple: one clue
mlr = sp(LinearRegression()).fit(tr_l[MLR], tr_l.actual)                                                      # multiple: many clues
te["lr_lag"] = mlr.predict(te[MLR])
poly = lambda d: make_pipeline(StandardScaler(), PolynomialFeatures(d, include_bias=False), StandardScaler(), Ridge(alpha=1.0))
pr = []
for d in range(1, 6):
    a, b = poly(d).fit(trn[POLY], trn.actual), poly(d).fit(tr_l[POLY], tr_l.actual)
    pr.append(dict(degree=d, train_MAE=mae(a.predict(trn[POLY]), trn.actual), val_MAE=mae(a.predict(val[POLY]), val.actual), test_MAE=mae(b.predict(tt[POLY]), tt.actual)))
pr = pd.DataFrame(pr)
BEST_D = int(pr.loc[pr.val_MAE.idxmin(), "degree"])
te["poly_lag"] = poly(BEST_D).fit(tr_l[POLY], tr_l.actual).predict(te[POLY])
pr.round(4).to_csv(f"{OUT}/poly_degree.csv", index=False)
ar, best_alpha = [], {}
for name, cls in [("Ridge", Ridge), ("Lasso", Lasso)]:
    for al in [0.001, 0.01, 0.1, 1, 10, 100, 1000]:
        a, b = sp(cls(alpha=al, max_iter=5000)).fit(trn[MLR], trn.actual), sp(cls(alpha=al, max_iter=5000)).fit(tr_l[MLR], tr_l.actual)
        ar.append(dict(model=name, alpha=al, val_MAE=mae(a.predict(val[MLR]), val.actual), test_MAE=mae(b.predict(tt[MLR]), tt.actual), nonzero=int((np.abs(b[-1].coef_) > 1e-9).sum())))
ar = pd.DataFrame(ar)
coefs = [pd.DataFrame(dict(model="Multiple (no penalty)", feature=MLR, coef=mlr[-1].coef_))]
for name, cls, key in [("Ridge", Ridge, "ridge_lag"), ("Lasso", Lasso, "lasso_lag")]:
    al = float(ar[ar.model == name].sort_values("val_MAE").iloc[0].alpha)
    best_alpha[name] = al
    fm = sp(cls(alpha=al, max_iter=5000)).fit(tr_l[MLR], tr_l.actual)
    te[key] = fm.predict(te[MLR])
    coefs.append(pd.DataFrame(dict(model=f"{name} (alpha {al:g})", feature=MLR, coef=fm[-1].coef_)))
ar.round(4).to_csv(f"{OUT}/reg_alpha.csv", index=False)
pd.concat(coefs).round(4).to_csv(f"{OUT}/reg_coefs.csv", index=False)
te["ens_lag"] = VotingRegressor([("ridge", sp(Ridge(alpha=1.0))), ("rf", rf()), ("hgb", HistGradientBoostingRegressor(random_state=42))]).fit(tr_l[LAG], tr_l.actual).predict(te[LAG])
te["base_usual"], te["base_last"], te["base_avg"] = te.usual, te.lag168, tr.actual.mean()
te["base_2wk"] = te.scaled
MODELS = {"rf_lag": "Random Forest (+ last week)", "hgb_lag": "Gradient Boosting (+ last week)",
          "lr_lag": "Multiple Linear Regression", "slr_lag": "Simple Linear Regression (last week only)", "poly_lag": f"Polynomial Regression (degree {BEST_D})",
          "ridge_lag": "Ridge Regression", "lasso_lag": "Lasso Regression", "ens_lag": "Ensemble (Ridge + Random Forest + Gradient Boosting)", "dt_lag": "Decision Tree (+ last week)", "rf_nolag": "Random Forest (no last week)",
          "base_usual": "Baseline: usual demand (station, weekday, hour)", "base_last": "Baseline: same hour last week", "base_2wk": "Baseline: usual pattern x last week's level",
          "base_avg": "Baseline: always the average"}
cols = list(MODELS)
te[cols] = te[cols].clip(lower=0)
te[["timestamp", "site_id", "actual", "hgb_q95"] + cols].round({c: 3 for c in ["actual", "hgb_q95"] + cols}).to_csv(f"{OUT}/predictions.csv", index=False)

# ---- 4. accuracy on the unseen test month (September)
t = te[te.timestamp <= TEST_END]
rows = []
y = t.actual
for k, name in MODELS.items():
    p = t[k]
    e = p - y
    nz = y >= 1                                                    # MAPE only on hours with real demand (avoids dividing by ~0)
    den = (y.abs() + p.abs())
    rows.append(dict(key=k, model=name, MAE=e.abs().mean(), MSE=(e ** 2).mean(), RMSE=np.sqrt((e ** 2).mean()),
                     R2=1 - (e ** 2).sum() / ((y - y.mean()) ** 2).sum(), WAPE=100 * e.abs().sum() / y.sum(),
                     MAPE=100 * (e[nz].abs() / y[nz]).mean(), sMAPE=100 * (2 * e.abs()[den > 0] / den[den > 0]).mean(),
                     MedAE=e.abs().median(), MaxAE=e.abs().max(), EVS=1 - e.var() / y.var(), Corr=np.corrcoef(p, y)[0, 1], Bias=e.mean()))
pd.DataFrame(rows).round(3).sort_values("MAE").to_csv(f"{OUT}/metrics.csv", index=False)

# ---- 5. recourse test: does moving cars with the busy-case forecast reduce unmet demand?
Fm, Am = t.pivot(index="timestamp", columns="site_id", values="hgb_q95"), t.pivot(index="timestamp", columns="site_id", values="actual")
res = []
for ts in Fm.index:
    f, a = Fm.loc[ts].values, Am.loc[ts].values
    o_a, s_a = np.maximum(a - cap, 0), np.maximum(cap - a, 0)
    x_f = plan_moves(np.maximum(f - cap, 0), np.maximum(cap - f, 0), D, MAX_KM)   # plan from forecast
    x_p = plan_moves(o_a, s_a, D, MAX_KM)                                          # best possible (knows real demand)
    res.append(dict(timestamp=ts, unmet_none=o_a.sum(), unmet_forecast=o_a.sum() - apply_plan(x_f, o_a, s_a).sum(),
                    unmet_perfect=o_a.sum() - x_p.sum()))
pd.DataFrame(res).to_csv(f"{OUT}/recourse_test.csv", index=False)

# ---- 6. small tables for the Insights page
h = g[(g.timestamp <= TEST_END)]
h.groupby("hour").actual.mean().rename("kwh").reset_index().to_csv(f"{OUT}/by_hour.csv", index=False)
h.groupby("dow").actual.mean().rename("kwh").reset_index().to_csv(f"{OUT}/by_weekday.csv", index=False)
h.groupby("site_id").actual.sum().rename("kwh").reset_index().to_csv(f"{OUT}/by_station.csv", index=False)
h.groupby(["dow", "hour"]).actual.mean().rename("kwh").reset_index().to_csv(f"{OUT}/by_hour_dow.csv", index=False)
h.assign(week=h.timestamp.dt.to_period("W").dt.start_time).groupby("week").actual.mean().rename("kwh").reset_index().to_csv(f"{OUT}/by_week.csv", index=False)

# ---- 7. classification: will demand be Low, Medium or High?  (logistic, SVM with / without PCA, tree, forest, ensemble, naive Bayes)
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.decomposition import PCA
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
CLASSES = ["Low", "Medium", "High"]
capmap = sites.set_index("site_id").capacity
level = lambda v, c: np.select([v / c < .10, v / c < .30], [0, 1], 2)              # Low < 10% of capacity, Medium < 30%, High above
g["cls"] = level(g.actual, g.site_id.map(capmap))
for col in ["usual", "lag168", "lag336", "level", "scaled"]:
    g["u_" + col] = g[col] / g.site_id.map(capmap)                                  # clues as a share of the station's capacity
CF = ["u_usual", "u_lag168", "u_lag336", "u_level", "u_scaled", "weekend", "hs", "hc", "charger_num"]
ctr = g[g.timestamp < SPLIT].dropna(subset=["lag168", "lag336", "level", "actual"])
cte = g[(g.timestamp >= SPLIT) & (g.timestamp <= TEST_END)].dropna(subset=["actual"]).sample(8000, random_state=42)
ctr_s = ctr.sample(10000, random_state=42)                                          # SVM is slow, so it learns from 10,000 rows
mk_rf = lambda: RandomForestClassifier(n_estimators=150, max_depth=14, min_samples_leaf=5, n_jobs=-1, random_state=42)
svc = lambda: SVC(kernel="rbf", C=2)
CM = {"Logistic Regression": (sp(LogisticRegression(max_iter=1000)), ctr), "SVM (without PCA)": (sp(svc()), ctr_s),
      "SVM (with PCA)": (make_pipeline(StandardScaler(), PCA(n_components=5, random_state=42), svc()), ctr_s),
      "Decision Tree": (DecisionTreeClassifier(max_depth=8, min_samples_leaf=30, random_state=42), ctr), "Random Forest": (mk_rf(), ctr),
      "Naive Bayes": (GaussianNB(), ctr),
      "Ensemble (voting)": (VotingClassifier([("lr", sp(LogisticRegression(max_iter=1000))), ("rf", mk_rf()), ("nb", GaussianNB())], voting="soft"), ctr)}
cm_rows, conf = [], []
def score(name, pred, n):
    p, r, f, _ = precision_recall_fscore_support(cte.cls, pred, average="macro", zero_division=0)
    cm_rows.append(dict(model=name, Accuracy=accuracy_score(cte.cls, pred), Precision=p, Recall=r, F1=f,
                        F1_weighted=precision_recall_fscore_support(cte.cls, pred, average="weighted", zero_division=0)[2], trained_on=n))
    for i, a in enumerate(CLASSES):
        for j, b in enumerate(CLASSES):
            conf.append(dict(model=name, actual=a, predicted=b, count=int(confusion_matrix(cte.cls, pred, labels=[0, 1, 2])[i, j])))
for name, (est, d) in CM.items():
    score(name, est.fit(d[CF], d.cls).predict(cte[CF]), len(d))
score("Baseline: same level as last week", level(cte.lag168, cte.site_id.map(capmap)), 0)
score("Baseline: always Medium", np.ones(len(cte), dtype=int), 0)
pd.DataFrame(cm_rows).round(4).sort_values("Accuracy", ascending=False).to_csv(f"{OUT}/cls_metrics.csv", index=False)
pd.DataFrame(conf).to_csv(f"{OUT}/cls_confusion.csv", index=False)
pd.DataFrame(dict(level=CLASSES, train=np.bincount(ctr.cls, minlength=3) / len(ctr), test=np.bincount(cte.cls, minlength=3) / len(cte))).round(4).to_csv(f"{OUT}/cls_dist.csv", index=False)
pca = make_pipeline(StandardScaler(), PCA(n_components=len(CF), random_state=42)).fit(ctr_s[CF])
ev = pca[-1].explained_variance_ratio_
pd.DataFrame(dict(component=np.arange(1, len(ev) + 1), ratio=ev, cumulative=ev.cumsum())).round(4).to_csv(f"{OUT}/pca_var.csv", index=False)
pts = cte.head(3000)
z = pca.transform(pts[CF])
pd.DataFrame(dict(pc1=z[:, 0], pc2=z[:, 1], level=[CLASSES[i] for i in pts.cls])).round(3).to_csv(f"{OUT}/pca_points.csv", index=False)
curve = []
for nc in [1, 2, 3, 5, 8]:
    est = make_pipeline(StandardScaler(), PCA(n_components=nc, random_state=42), svc()).fit(ctr_s[CF], ctr_s.cls)
    pr_ = est.predict(cte[CF])
    curve.append(dict(components=nc, Accuracy=accuracy_score(cte.cls, pr_)))
curve.append(dict(components=len(CF), Accuracy=float(pd.DataFrame(cm_rows).set_index("model").loc["SVM (without PCA)", "Accuracy"])))
pd.DataFrame(curve).round(4).to_csv(f"{OUT}/svm_pca_curve.csv", index=False)

# ---- 8. clustering: group the stations by their charging habits (K-means vs EM / Gaussian mixture)
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score, davies_bouldin_score, adjusted_rand_score
hh = g[g.timestamp <= TEST_END].dropna(subset=["actual"])
prof = hh.groupby(["site_id", "hour"]).actual.mean().unstack()
share = lambda lo, hi: prof.loc[:, lo:hi].sum(axis=1) / prof.sum(axis=1)
wk = hh.groupby(["site_id", "weekend"]).actual.mean().unstack()
feat = pd.DataFrame({"mean_kwh": prof.mean(axis=1), "night_share": share(0, 5), "morning_share": share(6, 11), "afternoon_share": share(12, 17),
                     "evening_share": share(18, 23), "weekend_ratio": wk[1] / wk[0].clip(lower=.01), "variability": hh.groupby("site_id").actual.std() / hh.groupby("site_id").actual.mean()})
Z = StandardScaler().fit_transform(feat.assign(mean_kwh=np.log1p(feat.mean_kwh)))
sc_rows = []
for k in range(2, 7):
    km = KMeans(k, n_init=10, random_state=42).fit(Z)
    em = GaussianMixture(k, covariance_type="diag", n_init=5, random_state=42).fit(Z)
    sc_rows.append(dict(k=k, kmeans_inertia=km.inertia_, kmeans_silhouette=silhouette_score(Z, km.labels_), em_bic=em.bic(Z), em_silhouette=silhouette_score(Z, em.predict(Z))))
pd.DataFrame(sc_rows).round(4).to_csv(f"{OUT}/cluster_scores.csv", index=False)
K = 3
km, em = KMeans(K, n_init=10, random_state=42).fit(Z), GaussianMixture(K, covariance_type="diag", n_init=5, random_state=42).fit(Z)
lab_km, lab_em, conf_em = km.labels_, em.predict(Z), em.predict_proba(Z).max(axis=1)
def order(lab):                                              # number clusters from lowest to highest average demand
    rank = feat.mean_kwh.groupby(lab).mean().rank().astype(int).to_dict()
    return np.array([rank[v] - 1 for v in lab])
lab_km, lab_em = order(lab_km), order(lab_em)
xy = PCA(2, random_state=42).fit_transform(Z)
out = feat.reset_index().assign(kmeans=lab_km, em=lab_em, em_confidence=conf_em, pc1=xy[:, 0], pc2=xy[:, 1])
out.round(4).to_csv(f"{OUT}/clusters.csv", index=False)
pd.DataFrame([dict(method="K-means", silhouette=silhouette_score(Z, lab_km), davies_bouldin=davies_bouldin_score(Z, lab_km)),
              dict(method="EM (Gaussian mixture)", silhouette=silhouette_score(Z, lab_em), davies_bouldin=davies_bouldin_score(Z, lab_em)),
              dict(method="Agreement (adjusted Rand)", silhouette=adjusted_rand_score(lab_km, lab_em), davies_bouldin=np.nan)]).round(4).to_csv(f"{OUT}/cluster_compare.csv", index=False)
pf = []
for method, lab in [("K-means", lab_km), ("EM (Gaussian mixture)", lab_em)]:
    for cl in range(K):
        ids = feat.index[lab == cl]
        for hr_, v in prof.loc[ids].mean().items():
            pf.append(dict(method=method, cluster=cl, hour=hr_, kwh=v, stations=len(ids)))
pd.DataFrame(pf).round(3).to_csv(f"{OUT}/cluster_profiles.csv", index=False)
print(pd.read_csv(f"{OUT}/metrics.csv")[["model", "MAE", "MSE", "RMSE", "R2"]].to_string(index=False))
print(pd.read_csv(f"{OUT}/cls_metrics.csv").to_string(index=False))
print(pd.read_csv(f"{OUT}/cluster_compare.csv").to_string(index=False))
print(pd.read_csv(f"{OUT}/recourse_test.csv").drop(columns="timestamp").sum().round(1))
print("active stations:", len(active))
