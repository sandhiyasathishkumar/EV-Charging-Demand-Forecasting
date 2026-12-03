"""Plain-English readings of every chart. Each function returns (inference, insight) built from the real numbers."""
import numpy as np
import pandas as pd
from src.ui import fmt_h, status

DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


# ---------- Charging data ----------
def hour_curve(c):
    H = c.H
    hi, lo = H.kwh.idxmax(), H.kwh.idxmin()
    busy = H[H.kwh >= .8 * H.kwh.max()].hour.astype(int).tolist()
    flat = H.kwh.max() / max(H.kwh.min(), .01) < 1.5
    tip = ("Demand is spread fairly evenly through the day, so overloads are not tied to one rush hour. Last week's demand at the same hour is a stronger clue than the hour alone." if flat else
           "Spare capacity matters most in these busy hours, so overloads are most likely there. This is why the hour of day is a key clue for the models.")
    return (f"Charging is highest at {fmt_h(int(H.hour[hi]))} (about {H.kwh.max():.1f} kWh per station) and lowest at {fmt_h(int(H.hour[lo]))} ({H.kwh.min():.1f} kWh), so the peak is {H.kwh.max() / max(H.kwh.min(), .01):.1f} times the quietest hour. "
            f"Hours above 80% of the peak run from {fmt_h(min(busy))} to {fmt_h(max(busy))}.",
            tip)


def weekday(c):
    W = c.W
    wk_end, wk_day = W[W.dow >= 5].kwh.mean(), W[W.dow < 5].kwh.mean()
    hi, lo = DAYS[int(W.loc[W.kwh.idxmax(), "dow"])], DAYS[int(W.loc[W.kwh.idxmin(), "dow"])]
    d = 100 * (wk_end / wk_day - 1)
    tip = ("Weekends and weekdays are almost the same here, so the weekday matters less than the level of recent weeks." if abs(d) < 10 else
           "Weekdays and weekends behave differently, so the models include a weekend flag and the same hour of last week as clues.")
    return (f"{hi} is the busiest day and {lo} the quietest. Weekends average {wk_end:.1f} kWh against {wk_day:.1f} kWh on weekdays, which is {abs(d):.0f}% {'more' if d > 0 else 'less'}.",
            tip)


def heat(c):
    hm = c.HD.set_index(["dow", "hour"]).kwh
    (d, h), v = hm.idxmax(), hm.max()
    return (f"The darkest cell is {DAYS[int(d)]} at {fmt_h(int(h))}, about {v:.1f} kWh per station, the busiest single slot of the week.",
            "Busy times are not the same every day, so one daily average would hide the real peaks. Weekday and hour are used together in the forecast.")


def top_stations(c):
    T = c.T.sort_values("kwh", ascending=False)
    tot = T.kwh.sum()
    return (f"Station {int(T.iloc[0].site_id)} alone supplies {100 * T.iloc[0].kwh / tot:.0f}% of all charging, and the 10 busiest stations supply {100 * T.head(10).kwh.sum() / tot:.0f}%. The busiest station handles {T.iloc[0].kwh / T.kwh.median():.1f} times the median station.",
            "Demand is concentrated in a few stations. These are the first to overload, so they are the main stations that need cars sent elsewhere.")


def spread(c):
    ids = list(c.S.site_id)
    top = [ids.index(int(s)) for s in c.T.nlargest(10, "kwh").site_id]
    sub = c.D[np.ix_(top, top)]
    d_top = sub[np.triu_indices(len(top), 1)].mean()
    d_all = c.D[np.triu_indices(len(ids), 1)].mean()
    near = np.mean([np.sort(np.delete(c.D[i], i))[0] for i in top])
    return (f"The 10 busiest stations are on average {d_top:.1f} km apart, compared with {d_all:.1f} km for all stations, so heavy demand is {'concentrated in one area' if d_top < .85 * d_all else 'spread across the city'}. "
            f"Each of them has another station about {near:.1f} km away on average.",
            "Because another station is usually close by, sending extra cars to a neighbour within about 10 km is realistic.")


def weekly(c):
    W = c.WK
    hi, lo = W.loc[W.kwh.idxmax()], W.loc[W.kwh.idxmin()]
    return (f"The weekly average swings from {lo.kwh:.1f} kWh (week of {lo.week:%d %b}) to {hi.kwh:.1f} kWh (week of {hi.week:%d %b}), a difference of {hi.kwh / max(lo.kwh, .01):.1f} times.",
            "Overall demand moves from week to week. That is why last week's demand is the strongest clue, and why a model trained only on old months can miss the current level.")


def sharing(c):
    s = c.R[["unmet_none", "unmet_forecast", "unmet_perfect"]].sum()
    return (f"Planning with the busy-case forecast cut unmet demand by {100 * (1 - s.unmet_forecast / s.unmet_none):.0f}% (from {s.unmet_none:.0f} to {s.unmet_forecast:.0f} kWh). Knowing the real demand would cut it by {100 * (1 - s.unmet_perfect / s.unmet_none):.1f}%.",
            "Sharing works, and the gap to perfect knowledge shows that better forecasts would help even more.")


# ---------- Demand forecast ----------
def fc_day(c, sid, hrs, cap):
    f, a = c.F.loc[hrs, sid], c.A.loc[hrs, sid]
    r = f.max() / cap * 100
    inf = f"The forecast peaks at {fmt_h(f.idxmax().hour)} with {f.max():.1f} kWh, which is {r:.0f}% of this station's capacity."
    if a.notna().any():
        inf += f" On this day the forecast missed real demand by {(f - a).abs().mean():.2f} kWh per hour on average."
    tip = ("This station gets close to its limit at the peak, so extra cars may have to be sent to a neighbour." if r >= 75 else
           "The station stays well inside its capacity all day, so it can also take cars from busier neighbours.")
    return inf, tip


def fc_strip(c, sid, hrs, cap):
    lab = [status(x) for x in c.F.loc[hrs, sid].values / cap]
    n = {k: lab.count(k) for k in ["Quiet", "Fairly busy", "Very busy"]}
    busy = [fmt_h(h) for h, l in enumerate(lab) if l != "Quiet"]
    tip = f"The best times to charge are the Quiet hours. The busier hours run from {busy[0]} to {busy[-1]}." if busy else "The station is quiet all day, so no hour needs to be avoided."
    return f"{n['Quiet']} of the 24 hours are Quiet, {n['Fairly busy']} are fairly busy and {n['Very busy']} are very busy.", tip


def fc_week(dd):
    hi, lo = dd.loc[dd.kwh.idxmax()], dd.loc[dd.kwh.idxmin()]
    return (f"The busiest of these days is {hi.label} ({hi.kwh:.0f} kWh) and the quietest is {lo.label} ({lo.kwh:.0f} kWh).",
            "Daily totals follow the weekly rhythm, so weekend days usually look different from weekdays.")


# ---------- Compare stations ----------
def cmp_lines(c, chosen, hrs):
    ids = list(c.S.site_id)
    parts, peaks = [], {}
    for s in chosen:
        r = 100 * c.F.loc[hrs, s] / c.capS[s]
        peaks[s] = r.max()
        parts.append(f"Station {s} peaks at {fmt_h(r.idxmax().hour)} using {r.max():.0f}% of its capacity")
    inf = "; ".join(parts) + "."
    if len(chosen) >= 2:
        hi, lo = max(peaks, key=peaks.get), min(peaks, key=peaks.get)
        tip = f"Station {lo} has more spare room than Station {hi}, and they are {c.D[ids.index(hi), ids.index(lo)]:.1f} km apart, so {lo} could take cars from {hi} if needed."
    else:
        tip = "Pick a second station to see which one has more spare room."
    return inf, tip


def cmp_all(avg, chosen):
    a = avg.reset_index(drop=True)
    ranks = ", ".join(f"Station {s} is #{int(a.index[a.site_id == s][0]) + 1}" for s in chosen)
    return (f"The busiest station averages {a.kwh.iloc[0]:.1f} kWh per hour, {a.kwh.iloc[0] / max(a.kwh.median(), .01):.1f} times the median station, while the quietest averages {a.kwh.iloc[-1]:.1f}. Ranking out of {len(a)}: {ranks}.",
            "Stations differ a lot in size. That is why capacity-based measures (share of capacity) are fairer than raw kWh.")


# ---------- Smart allocation / map ----------
def plan_map(mv, n_over, over_sum, x_sum, maxkm):
    if n_over == 0:
        return ("No station is expected to be too full at this time, so there is nothing to move.", "Pick a busier hour, such as an evening peak, to see the plan in action.")
    if not len(mv):
        return (f"{n_over} station(s) may be too full, but no station within {maxkm} km has enough free capacity.", "Raise the distance limit in Settings to allow longer trips.")
    return (f"{n_over} station(s) are too full. The plan makes {len(mv)} move(s) totalling {mv.kWh.sum():.0f} kWh, with an average trip of {mv.km.mean():.1f} km and at most {mv.km.max():.1f} km.",
            f"Every move stays within your {maxkm} km limit, so cars only go to nearby stations. The plan can handle {100 * x_sum / max(over_sum, .01):.0f}% of the extra demand.")


def plan_bars(mv):
    by = mv.groupby("From").kWh.sum().sort_values(ascending=False)
    return (f"{by.index[0]} sends away the most ({by.iloc[0]:.1f} kWh, {100 * by.iloc[0] / by.sum():.0f}% of everything moved).",
            f"{by.index[0]} is the main bottleneck at this time. Adding chargers there would reduce the need to move cars.")


def plan_check(before, after):
    if before < .05:
        return ("In reality no station was overloaded at this time.", "The plan was a safe precaution. It moved cars that turned out not to be needed.")
    return (f"Real unmet demand fell from {before:.1f} kWh to {after:.1f} kWh, which is {100 * (1 - after / before):.0f}% less.",
            "The plan is made from a forecast and then corrected once the real demand is known. That correction is the recourse step.")


def map_now(ids, ratio):
    lab = [status(r) for r in ratio]
    i = int(np.argmax(ratio))
    return (f"{lab.count('Quiet')} stations are Quiet, {lab.count('Fairly busy')} fairly busy and {lab.count('Very busy')} very busy. The busiest is Station {ids[i]} at {ratio[i] * 100:.0f}% of its capacity.",
            f"{lab.count('Quiet')} Quiet stations have plenty of free chargers and are the first choice for receiving cars from busy ones.")


# ---------- Forecast accuracy: regression ----------
def reg_metric(M, metric):
    asc = metric != "R2"
    Ms = M.sort_values(metric, ascending=asc)
    best = Ms.iloc[0]
    learned = M[~M.model.str.startswith("Baseline")]
    ml = Ms[~Ms.model.str.startswith("Baseline")].iloc[0]
    usual = M[M.key == "base_usual"].iloc[0][metric]
    beat = int((learned[metric] < usual).sum() if asc else (learned[metric] > usual).sum())
    return (f"On {metric}, the best model is {best.model} ({best[metric]:.2f}). The best machine-learning model is {ml.model} ({ml[metric]:.2f}). {beat} of {len(learned)} learned models beat the simple 'usual demand' rule.",
            "Simple rules are hard to beat because charging repeats every week. A learned model has to find extra patterns on top of that.")


def reg_simple(slope, icpt, r2, mae):
    return (f"Each extra kWh charged last week adds about {slope:.2f} kWh this week (plus {icpt:.2f}). With only this one clue the error is {mae:.2f} kWh and R² is {r2:.2f}, and many dots sit far from the line.",
            "One clue is not enough. Combining several clues, as multiple regression does, should fit better.")


def reg_multi(co):
    s = co.reindex(co.coef.abs().sort_values(ascending=False).index)
    return (f"The two clues with the biggest weight are {s.feature.iloc[0]} and {s.feature.iloc[1]}. The smallest weight belongs to {s.feature.iloc[-1]}.",
            "Recent demand carries most of the forecast. Clues like hour or weekend add small corrections on top.")


def reg_poly(PD):
    best = PD.loc[PD.val_MAE.idxmin()]
    hi = PD.iloc[-1]
    return (f"Validation error is lowest at degree {int(best.degree)} ({best.val_MAE:.2f} kWh). At degree {int(hi.degree)} the training error is {hi.train_MAE:.2f} but the validation error is {hi.val_MAE:.2f}.",
            "Bending the line more makes it fit the training months better, but beyond a point it only memorises them. We pick the degree on August, not on the test month.")


def reg_reg(RA, RC, nice):
    out = []
    for m in ["Ridge", "Lasso"]:
        b = RA[RA.model == m].sort_values("val_MAE").iloc[0]
        out.append((m, b))
    zero = RC[RC.model.str.startswith("Lasso") & (RC.coef.abs() < 1e-9)].feature.map(nice).tolist()
    inf = (f"Best penalty by validation: Ridge alpha {out[0][1].alpha:g} (error {out[0][1].val_MAE:.2f}) and Lasso alpha {out[1][1].alpha:g} (error {out[1][1].val_MAE:.2f}). "
           f"At its best setting Lasso keeps {int(out[1][1].nonzero)} of 9 clues" + (f" and sets {', '.join(zero)} to zero." if zero else "."))
    return inf, "A penalty keeps the weights small and guards against overfitting. Lasso also tells us which clues are not needed."


def reg_week(sub, keys, names):
    maes = {k: float((sub[k] - sub.actual).abs().mean()) for k in keys}
    if not maes:
        return "No model selected.", "Pick at least one model above."
    best = min(maes, key=maes.get)
    pk = sub.actual.idxmax()
    return (f"In this week, {names[best]} has the smallest error ({maes[best]:.2f} kWh). Real demand peaked at {sub.actual.max():.1f} kWh on {pk:%a} at {fmt_h(pk.hour)}; that model predicted {sub.loc[pk, best]:.1f} kWh then.",
            "Models follow the daily rhythm well but usually under-predict the sharpest peaks.")


def reg_scatter(tt, mk, name):
    top = tt[tt.actual >= tt.actual.quantile(.95)]
    return (f"{name} has correlation {tt[mk].corr(tt.actual):.2f} with real demand. For the busiest 5% of hours, real demand averages {top.actual.mean():.1f} kWh but the model predicts {top[mk].mean():.1f} kWh.",
            "Dots below the red line are under-predictions. Average-type models smooth out spikes, which is why planning uses a separate busy-case model.")


def reg_hours(eh, name):
    hi, lo = eh.loc[eh.MAE.idxmax()], eh.loc[eh.MAE.idxmin()]
    return (f"{name} makes its largest mistakes at {fmt_h(int(hi.hour))} ({hi.MAE:.2f} kWh) and its smallest at {fmt_h(int(lo.hour))} ({lo.MAE:.2f} kWh).",
            "Errors are largest when demand is highest, which are exactly the hours that matter for overloads.")


# ---------- Forecast accuracy: busy level ----------
def cls_metric(T, metric):
    Ts = T.sort_values(metric, ascending=False)
    ml = Ts[~Ts.model.str.startswith("Baseline")].iloc[0]
    rule = T[T.model == "Baseline: same level as last week"].iloc[0]
    return (f"By {metric}, {ml.model} is the best learned classifier ({ml[metric]:.2f}). The simple rule 'same level as last week' scores {rule[metric]:.2f}.",
            "Learned classifiers do not clearly beat the weekly rule. Linear or bell-shaped assumptions (Logistic Regression, Naive Bayes) fit this data less well than SVM or trees.")


def cls_conf(cc, pick):
    ls = ["Low", "Medium", "High"]
    rec = {a: cc.loc[a, a] / max(cc.loc[a].sum(), 1) for a in ls}
    err = cc.stack()
    err = err[[i[0] != i[1] for i in err.index]]
    (ra, rp), n = err.idxmax(), err.max()
    best, worst = max(rec, key=rec.get), min(rec, key=rec.get)
    return (f"{pick} finds {100 * rec[best]:.0f}% of the {best} hours but only {100 * rec[worst]:.0f}% of the {worst} hours. The most common mistake is calling {ra} hours '{rp}' ({int(n)} times).",
            "Mistakes mostly happen between neighbouring levels, which is a mild error. Confusing Low with High would be much worse.")


def cls_pcavar(PV):
    return (f"The first component keeps {100 * PV.ratio.iloc[0]:.0f}% of the information and the first five keep {100 * PV.cumulative.iloc[4]:.0f}%.",
            "The clues overlap a lot (last week, usual demand and recent level move together), so a few components can stand in for all 9 clues.")


def cls_pcapts(PP):
    m = PP.groupby("level").pc1.mean()
    return (f"On component 1 the average position is Low {m['Low']:.1f}, Medium {m['Medium']:.1f} and High {m['High']:.1f}.",
            "The three levels are lined up along component 1 and overlap in the middle, so the classes are separable but not cleanly. This explains why accuracy stops well below 100%.")


def cls_curve(SC):
    one, five, full = SC.iloc[0], SC[SC.components == 5].iloc[0], SC.iloc[-1]
    return (f"With 1 component the SVM scores {100 * one.Accuracy:.0f}%, with 5 components {100 * five.Accuracy:.0f}%, and with all {int(full.components)} clues (no PCA) {100 * full.Accuracy:.0f}%.",
            "A few components are enough to get close to the full model. PCA makes the SVM simpler and faster at little cost in accuracy.")


def cls_dist(CD):
    hi = CD[CD.level == "High"].iloc[0]
    return (f"High-demand hours rose from {100 * hi.train:.0f}% of the training months to {100 * hi.test:.0f}% of September.",
            "September was busier than the months the models learned from. Such a shift is a main reason why test accuracy is lower than it looks in training.")


# ---------- Forecast accuracy: station groups ----------
def grp_maps(CL):
    km, em = CL.kmeans.value_counts().sort_index(), CL.em.value_counts().sort_index()
    same = int((CL.kmeans == CL.em).sum())
    return (f"K-means group sizes: {', '.join(str(v) for v in km)}. EM group sizes: {', '.join(str(v) for v in em)}. {same} of {len(CL)} stations get the same group from both methods.",
            "Groups are numbered from lowest to highest demand. Where the methods disagree, the station sits near a boundary between two groups.")


def grp_scatter(CL):
    low = CL[CL.em_confidence < .8].site_id.astype(int).tolist()
    return (f"EM is at least 80% sure about {len(CL) - len(low)} of {len(CL)} stations. Less certain stations: {', '.join(map(str, low)) if low else 'none'}.",
            "K-means gives only a hard answer. EM also shows how sure it is, so borderline stations can be spotted.")


def grp_profile(P):
    rows = [(int(cl) + 1, g.loc[g.kwh.idxmax(), "hour"], g.kwh.max(), int(g.stations.iloc[0])) for cl, g in P.groupby("cluster")]
    same = len({int(r[1]) for r in rows}) == 1
    txt = "; ".join(f"Group {r[0]} ({r[3]} stations) peaks at {fmt_h(int(r[1]))} with {r[2]:.1f} kWh" for r in rows)
    return (txt + ".", "All groups peak at the same time and differ mainly in how much they charge." if same else "The groups differ both in how much they charge and in when they peak.")


def grp_k(CS):
    k1, k2 = int(CS.loc[CS.kmeans_silhouette.idxmax(), "k"]), int(CS.loc[CS.em_bic.idxmin(), "k"])
    return (f"K-means silhouette is highest at k={k1}, and EM's BIC is lowest at k={k2}. The elbow in the K-means curve flattens after a few groups.",
            "We use 3 groups so the story stays simple. The scores show how clearly the stations separate, not a single correct answer.")


def reg_coefs(cf):
    tot = cf.assign(a=cf.coef.abs()).groupby("model").a.sum()
    names = tot.index.tolist()
    low = tot.idxmin()
    return (f"Total size of the weights: " + ", ".join(f"{m} {v:.2f}" for m, v in tot.items()) + f". {low} has the smallest weights.",
            "Both penalties shrink the weights. Smaller weights mean a calmer model that reacts less to noise in the training months.")
