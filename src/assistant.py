"""A small rule-based assistant. It answers from the project's own data and a short project Q&A list.
No internet or API key is needed, so it works on any free hosting."""
import datetime as dt
from datetime import timedelta
import difflib
import re
import numpy as np
import pandas as pd
from src.core import plan_moves
from src.ui import fmt_h, status

FAQ = [
    dict(q="Explain your project in simple words", kw=["explain", "project", "about your project", "summary", "what is this"],
         a="We predict how much charging each EV station will need in the coming hours. When a station will be too full, we suggest sending the extra cars to nearby stations that have free chargers. "
           "Part 1 is **forecasting** (machine learning). Part 2 is **recourse optimization** (a small linear program that decides which car goes where)."),
    dict(q="What is recourse?", kw=["recourse"],
         a="Recourse means **fixing a problem after it appears**. We first make a plan from the forecast. When the real demand is known, we correct the plan: cars that cannot be served at a full station are sent to a nearby station with free chargers."),
    dict(q="What is forecasting?", kw=["forecasting", "forecast mean", "what is forecast"],
         a="Forecasting means guessing the future from the past. We look at past charging data (hour, weekday, last week's demand) and predict how many kWh each station will need."),
    dict(q="Why is this project useful?", kw=["useful", "use of", "why this project", "benefit", "application", "importance"],
         a="Drivers wait less because they know which station is free. Station owners use all stations evenly instead of one being crowded and another empty. Power companies get a smoother load on the grid. City planners see where more chargers are needed."),
    dict(q="Which dataset did you use?", kw=["dataset", "data set", "data source", "which data"],
         a="Hourly charging demand (kWh) of 47 stations in Johannesburg, 1 April to 30 September 2023, with station locations, charger counts and a distance table. 12 stations had zero demand the whole time, so we use {n} stations."),
    dict(q="Why not an Indian dataset?", kw=["india", "indian", "why johannesburg", "other country"],
         a="Hourly station-wise charging data is not publicly available for India. We used a public open dataset. The method does not depend on the city: with hourly data from Indian stations the same pipeline can be run again."),
    dict(q="Which models did you use?", kw=["which model", "models used", "algorithm", "what models"],
         a="Linear Regression, Random Forest and Gradient Boosting, compared with simple rules (same hour last week, usual demand, always the average). We also trained a **busy-case** Gradient Boosting model for planning."),
    dict(q="What is the best model?", kw=["best model", "accuracy", "result", "how good", "performance", "which is best"],
         a="Best machine-learning model: **{best}**, average error {best_mae} kWh per station-hour (R² {best_r2}). The most accurate method overall was **{top}** (error {top_mae} kWh). Both numbers come from September, which no model saw during training."),
    dict(q="Why does a simple rule beat machine learning?", kw=["simple rule", "baseline", "beat", "better than ml", "why last week"],
         a="Charging habits repeat every week, so 'same hour last week' is a very strong clue. Our models use more information, but with only five months of data they could not beat it. Reporting this honestly is a result in itself: machine learning is not always better than a simple rule. "
           "The ML part still matters for planning, because the busy-case model predicts spikes."),
    dict(q="What are MAE, MSE, RMSE and R²?", kw=["mae", "mse", "rmse", "r2", "r²", "r squared", "wape", "metric"],
         a="**MAE** is the average mistake in kWh (smaller is better). **MSE** is the average of the squared mistakes, so big mistakes count a lot. **RMSE** is the square root of MSE, back in kWh. **R²** tells how much of the ups and downs the model explains (1 is perfect, 0 means no better than the average). **WAPE** is total error as a % of total demand."),
    dict(q="What is a lag feature?", kw=["lag", "last week feature", "same hour"],
         a="A lag feature is an older value used as a clue. Our main one is **demand at the same hour one week earlier**. We only use values from the past, never the value we are trying to predict."),
    dict(q="How did you split the data? Why not randomly?", kw=["split", "train test", "random split", "randomly", "train and test", "testing"],
         a="By time: trained on April to August, tested on September. A random split would mix neighbouring hours into both sets, so the model would peek at the answer and the score would look better than it really is."),
    dict(q="What is data leakage?", kw=["leakage", "leak", "cheating", "peeking"],
         a="Leakage means the model sees information it would not have in real life, such as the future or the answer itself. It makes the score look great but fails on new data. We avoid it by splitting by time and using only past values as features."),
    dict(q="How does the optimization work?", kw=["optimization", "optimisation", "linear program", "lp", "how does planning", "how do you move"],
         a="For each hour: **overflow** = forecast demand above a station's capacity, **spare** = free capacity at other stations. A linear program decides how many kWh to move from each full station to each station within the distance limit (10 km by default). "
           "Rules: never move more than the overflow, never send more than the spare, and prefer the shortest distance."),
    dict(q="Why a busy-case forecast?", kw=["busy-case", "busy case", "quantile", "95", "percentile", "why q95"],
         a="An average forecast smooths out spikes, so it almost never predicts an overload and the planner has nothing to fix. The busy-case model predicts the 95th percentile, demand that is exceeded only 5% of the time, so it warns about overloads in time."),
    dict(q="Does sharing cars really help?", kw=["does sharing", "unmet", "recourse result", "improve", "reduce", "help"],
         a="In September, unmet demand was **{none} kWh** with no sharing and **{fc} kWh** when we planned from the busy-case forecast (**{red}% less**). With perfect knowledge of real demand it would drop to {perfect} kWh, so better forecasts would help even more."),
    dict(q="How did you calculate capacity?", kw=["capacity", "assumption"],
         a="Capacity of a station = number of chargers × average charger power (kW), which gives kWh per hour. The dataset has no real queue or timetable data, so this is an assumption and we say so."),
    dict(q="Is it real time or live?", kw=["live", "real time", "real-time"],
         a="No. Live per-station demand is not public. The app uses history and forecasts one week ahead. With live data the same pipeline could be re-run every hour."),
    dict(q="What are the limitations?", kw=["limitation", "weakness", "drawback", "problem"],
         a="The simple last-week rule was the most accurate. Forecasts look one week ahead. Capacity is an assumption. Weather, holidays and traffic are not used. The data is from Johannesburg. 12 stations with zero demand were left out."),
    dict(q="What is your future work?", kw=["future", "improve more", "next step", "extend"],
         a="Add weather and holidays, use Indian charging data, use more months of history, add a recourse plan that allows for forecast uncertainty, and connect live data."),
    dict(q="What is Ridge and Lasso regression?", kw=["ridge", "lasso", "regularization", "regularisation", "penalty"],
         a="Both are multiple linear regression with a **penalty** that keeps the weights small, which reduces overfitting. **Ridge** shrinks all weights a little. **Lasso** can push the weights of useless clues to exactly zero, so it also selects the important clues. We choose the penalty strength on August, not on the test month."),
    dict(q="What is polynomial regression?", kw=["polynomial", "degree", "curve"],
         a="Polynomial regression lets the fitted line bend, so it can follow curves such as the evening peak. A higher degree bends more. Too high a degree memorises the training data (overfitting), so we choose the degree on August (validation)."),
    dict(q="What is logistic regression used for here?", kw=["logistic"],
         a="Despite its name, logistic regression is a classifier. Here it predicts whether a station-hour will have Low, Medium or High demand from clues like last week's level and the hour."),
    dict(q="What is PCA and why use it with SVM?", kw=["pca", "principal component", "svm"],
         a="PCA turns the clues into a few new components that keep most of the information. SVM with PCA is simpler and faster; SVM without PCA uses all clues. We compare both in Forecast accuracy > Busy level."),
    dict(q="K-means vs EM: what is the difference?", kw=["k-means", "kmeans", "k means", "em algorithm", "gaussian mixture", "clustering", "cluster"],
         a="K-means puts every station in exactly one group (nearest centre). EM (Gaussian mixture) gives each station a probability for every group and allows groups of different shapes. We group stations by their charging habits and compare both in Forecast accuracy > Station groups."),
    dict(q="What is Naive Bayes?", kw=["naive bayes", "naive", "bayes"],
         a="Naive Bayes is a fast classifier that uses probabilities and assumes the clues are independent of each other. That assumption is not really true here (last week and usual demand are related), so it is weaker than SVM or the tree models."),
    dict(q="What is an ensemble?", kw=["ensemble", "voting", "boosting"],
         a="An ensemble combines several models. In voting, different models predict and the average (or majority) is the answer. Gradient Boosting is also an ensemble: trees built one after another, each fixing the previous mistakes."),
    dict(q="What does kWh mean?", kw=["kwh", "kilowatt"],
         a="kWh (kilowatt-hour) is the amount of electricity delivered. A station's demand in an hour is the energy its cars charge in that hour. A 22 kW charger can deliver up to 22 kWh in one hour."),
    dict(q="What does a free station mean?", kw=["free station", "what is free", "mean by free"],
         a="A station is free when it uses only a small share of its charging capacity at that hour. We call it Quiet below 35% of capacity, fairly busy up to 75%, and very busy above that."),
    dict(q="How accurate is the forecast?", kw=["how accurate", "accuracy of forecast", "forecast error", "how reliable"],
         a="In the September test the best machine-learning model {best} was off by about {best_mae} kWh per station-hour on average (R² {best_r2}). It is a good estimate, not an exact count."),
]


def vals(c):
    s = c.R[["unmet_none", "unmet_forecast", "unmet_perfect"]].sum()
    return dict(n=len(c.S), best=c.BEST.model, best_mae=f"{c.BEST.MAE:.2f}", best_r2=f"{c.BEST.R2:.2f}", top=c.TOP.model, top_mae=f"{c.TOP.MAE:.2f}",
                none=f"{s.unmet_none:.0f}", fc=f"{s.unmet_forecast:.0f}", perfect=f"{s.unmet_perfect:.0f}", red=f"{100 * (1 - s.unmet_forecast / s.unmet_none):.0f}")


def faq_text(item, c):
    return item["a"].format(**vals(c))


STOP = set("a an the is are of to in on at for and or what why how does do did i you it this that with be can".split())


def _faq(q, c):
    t = q.lower()
    words = set(re.findall(r"[a-z0-9²]+", t)) - STOP
    best, score = None, 0.0
    for it in FAQ:
        text = (it["q"] + " " + it["a"]).lower()
        sc = sum(3 for k in it["kw"] if k in t) + 0.5 * len(words & set(it["q"].lower().split())) + 0.15 * len(words & set(re.findall(r"[a-z0-9²]+", text)))
        if sc > score:
            best, score = it, sc
    if best and score >= 1.2:
        return faq_text(best, c)
    close = difflib.get_close_matches(q, [i["q"] for i in FAQ], n=1, cutoff=.4)
    return faq_text(next(i for i in FAQ if i["q"] == close[0]), c) if close else None


def _hour(t):
    m = re.search(r"\b(\d{1,2})\s*(am|pm)\b", t)
    if m:
        return int(m[1]) % 12 + (12 if m[2] == "pm" else 0)
    m = re.search(r"\b(\d{1,2}):00\b", t)
    if m and int(m[1]) < 24:
        return int(m[1])
    for word, h in [("midnight", 0), ("noon", 12), ("morning", 8), ("afternoon", 14), ("evening", 18), ("night", 21)]:
        if word in t:
            return h
    return None


def _date(t, c):
    mon = {"sep": 9, "oct": 10}
    try:
        m = re.search(r"2023-(\d{2})-(\d{2})", t)
        if m:
            return dt.date(2023, int(m[1]), int(m[2])), ""
        m = re.search(r"\b(\d{1,2})(?:st|nd|rd|th)?\s*(?:of\s*)?(sep|oct)[a-z]*", t)
        if m:
            return dt.date(2023, mon[m[2]], int(m[1])), ""
        m = re.search(r"\b(sep|oct)[a-z]*\s*(\d{1,2})", t)
        if m:
            return dt.date(2023, mon[m[1]], int(m[2])), ""
    except ValueError:
        return None, ""
    if "tomorrow" in t:
        return c.last.replace(day=1) if False else dt.date(2023, 10, 1), " (the data ends on 30 Sep 2023, so I treated 'tomorrow' as 1 Oct 2023)"
    if "today" in t:
        return dt.date(2023, 9, 30), " (I treated 'today' as 30 Sep 2023, the last day of the data)"
    return None, ""


def _when(t, c):
    day, extra = _date(t, c)
    hr = _hour(t)
    notes = []
    if day is None:
        day = c.DEF.date()
        notes.append(f"date {day:%d %b}")
    if hr is None:
        hr = c.DEF.hour
        notes.append(f"time {fmt_h(hr)}")
    ts = pd.Timestamp(day) + pd.Timedelta(hours=hr)
    note = ("*(I assumed " + " and ".join(notes) + ".)*" if notes else "") + (f" *{extra.strip()}*" if extra else "")
    return ts, note.strip()


def _range(c):
    return f"I only have forecasts from {c.first:%d %b} to {c.last:%d %b %Y}."


def _forecast(t, c, sid):
    if sid not in set(c.S.site_id):
        return f"Station {sid} is not in my data. The active stations are: {', '.join(map(str, c.S.site_id))}."
    ts, note = _when(t, c)
    if ts not in c.F.index:
        return _range(c)
    p, cap = c.F.loc[ts, sid], c.capS[sid]
    out = (f"**Station {sid}**, {ts:%A %d %b %Y}, {fmt_h(ts.hour)}: about **{p:.1f} kWh** expected ({status(p / cap)}, {100 * p / cap:.0f}% of its {cap:.0f} kWh/h capacity). "
           f"Same hour last week: {c.LAST.loc[ts, sid]:.1f} kWh.")
    if not np.isnan(c.A.loc[ts, sid]):
        out += f" The real demand was {c.A.loc[ts, sid]:.1f} kWh."
    return out + " " + note


def _free(t, c, sids):
    ts, note = _when(t, c)
    if ts not in c.F.index:
        return _range(c)
    ids = list(c.S.site_id)
    f = c.F.loc[ts].values
    ratio = f / c.cap
    if sids and sids[0] in ids:
        i0 = ids.index(sids[0])
        cand = [j for j in np.argsort(c.D[i0]) if j != i0 and ratio[j] < .6][:5]
        lines = [f"- Station {ids[j]}: {c.D[i0, j]:.1f} km away, {ratio[j] * 100:.0f}% used, about {max(c.cap[j] - f[j], 0):.0f} kWh/h free" for j in cand]
        head = f"Nearest stations to **Station {sids[0]}** with free chargers on **{ts:%A %d %b}, {fmt_h(ts.hour)}**:"
    else:
        cand = list(np.argsort(ratio)[:6])
        lines = [f"- Station {ids[j]}: {ratio[j] * 100:.0f}% used, about {max(c.cap[j] - f[j], 0):.0f} kWh/h free ({int(c.nch[ids[j]])} charger(s))" for j in cand]
        head = f"Stations with the most free chargers on **{ts:%A %d %b}, {fmt_h(ts.hour)}**:"
    if not lines:
        return head + " none within a reasonable distance. " + note
    return head + "\n" + "\n".join(lines) + "\n\n" + note


def _network(t, c):
    ts, note = _when(t, c)
    if ts not in c.F.index:
        return _range(c)
    f = c.F.loc[ts]
    ratio = (f.values / c.cap)
    ids = list(c.S.site_id)
    hi, lo = np.argsort(ratio)[::-1][:3], np.argsort(ratio)[:3]
    return (f"On **{ts:%A %d %b}, {fmt_h(ts.hour)}** the forecast for all {len(ids)} stations is **{f.sum():.0f} kWh** in total ({100 * f.sum() / c.cap.sum():.0f}% of total capacity). "
            f"Busiest: {', '.join(f'Station {ids[j]} ({ratio[j] * 100:.0f}%)' for j in hi)}. Quietest: {', '.join(f'Station {ids[j]} ({ratio[j] * 100:.0f}%)' for j in lo)}. {note}")


def _best_time(t, c, sid):
    if sid not in set(c.S.site_id):
        return f"Station {sid} is not in my data."
    day, extra = _date(t, c)
    day = day or c.DEF.date()
    hrs = pd.date_range(pd.Timestamp(day), periods=24, freq="h")
    if hrs[0] not in c.F.index:
        return _range(c)
    f = c.F.loc[hrs, sid]
    cap = c.capS[sid]
    q = f.nsmallest(3)
    return (f"At **Station {sid}** on **{day:%A %d %b}** the quietest times are {', '.join(f'{fmt_h(i.hour)} ({v / cap * 100:.0f}% used)' for i, v in q.items())}. "
            f"The busiest hour is {fmt_h(f.idxmax().hour)} ({f.max() / cap * 100:.0f}% used). {extra.strip()}")


def _compare(t, c, sids):
    a, b = sids[0], sids[1]
    ids = list(c.S.site_id)
    if a not in ids or b not in ids:
        return "One of those stations is not in my data."
    ts, note = _when(t, c)
    if ts not in c.F.index:
        return _range(c)
    rows = [f"- Station {s}: {c.F.loc[ts, s]:.1f} kWh expected, {100 * c.F.loc[ts, s] / c.capS[s]:.0f}% of capacity ({status(c.F.loc[ts, s] / c.capS[s])}), {int(c.nch[s])} charger(s)" for s in (a, b)]
    return f"**Station {a} vs Station {b}**, {ts:%A %d %b}, {fmt_h(ts.hour)}:\n" + "\n".join(rows) + f"\n\nThey are {c.D[ids.index(a), ids.index(b)]:.1f} km apart. {note}"


def _info(c, sid):
    if sid not in set(c.S.site_id):
        return f"Station {sid} is not in my data."
    rank = int(c.T.sort_values("kwh", ascending=False).reset_index(drop=True).index[c.T.sort_values("kwh", ascending=False).reset_index(drop=True).site_id == sid][0]) + 1
    return f"**Station {sid}** has {int(c.nch[sid])} charger(s) and a capacity of about {c.capS[sid]:.0f} kWh per hour. It ranks #{rank} of {len(c.S)} for total charging between April and September."


def _planner(t, c, sids):
    ts, note = _when(t, c)
    if ts not in c.FP.index:
        return _range(c)
    f = c.FP.loc[ts].values
    over, spare = np.maximum(f - c.cap, 0), np.maximum(c.cap - f, 0)
    x = plan_moves(over, spare, c.D, 10)
    ids = list(c.S.site_id)
    head = f"At **{ts:%A %d %b}, {fmt_h(ts.hour)}**: **{int((over > 0).sum())} stations** may be too full (extra demand {over.sum():.0f} kWh). {note}"
    i, j = np.nonzero(x > 0.01)
    if sids and sids[0] in ids:
        k0 = ids.index(sids[0])
        sel = [(a, b) for a, b in zip(i, j) if a == k0]
        if not sel:
            near = [b for b in np.argsort(c.D[k0]) if b != k0 and f[b] / c.cap[b] < .35][:3]
            return (f"Station {sids[0]} is not expected to be too full at this time, so no cars need to be moved. If you want to charge elsewhere, the nearest quiet stations are "
                    f"{', '.join(f'Station {ids[b]} ({c.D[k0, b]:.1f} km)' for b in near)}. {note}")
        return head + "\n" + "\n".join(f"- Station {ids[a]} → Station {ids[b]}: {x[a, b]:.1f} kWh ({c.D[a, b]:.1f} km)" for a, b in sel)
    if not len(i):
        return head + " No move is needed, or no nearby station has free chargers."
    order = np.argsort(-x[i, j])[:5]
    return head + f" The plan can move **{x.sum():.0f} kWh**. Biggest moves:\n" + "\n".join(f"- Station {ids[i[k]]} → Station {ids[j[k]]}: {x[i[k], j[k]]:.1f} kWh ({c.D[i[k], j[k]]:.1f} km)" for k in order)


MODEL_WORDS = {"simple linear": "slr_lag", "multiple linear": "lr_lag", "polynomial": "poly_lag", "ridge": "ridge_lag", "lasso": "lasso_lag",
               "decision tree": "dt_lag", "random forest": "rf_lag", "gradient boosting": "hgb_lag", "ensemble": "ens_lag"}
METRICS = {"mae": "MAE", "mse": "MSE", "rmse": "RMSE", "r2": "R2", "r²": "R2", "r squared": "R2", "wape": "WAPE", "mape": "MAPE", "bias": "Bias"}


def _model_metric(t, c):
    key = next((k for w, k in MODEL_WORDS.items() if w in t), None)
    if "classif" in t or re.search(r"\b(svm|naive|logistic|precision|recall|f1)\b", t):
        for w, name in [("svm", "SVM (with PCA)" if "with pca" in t or "using pca" in t else "SVM (without PCA)"), ("naive", "Naive Bayes"), ("logistic", "Logistic Regression"),
                        ("decision tree", "Decision Tree"), ("random forest", "Random Forest"), ("ensemble", "Ensemble (voting)")]:
            if w in t:
                r = c.CM[c.CM.model == name]
                if len(r):
                    r = r.iloc[0]
                    return f"**{name}** (busy level classifier): accuracy {r.Accuracy * 100:.1f}%, precision {r.Precision:.2f}, recall {r.Recall:.2f}, F1 {r.F1:.2f}."
    if key:
        r = c.M[c.M.key == key]
        if len(r):
            r = r.iloc[0]
            m = next((v for k, v in METRICS.items() if re.search(rf"\b{re.escape(k)}\b", t)), None)
            if m:
                return f"{r.model}: {m} = **{r[m]:.2f}** (September test)."
            return f"**{r.model}**: MAE {r.MAE:.2f}, MSE {r.MSE:.1f}, RMSE {r.RMSE:.2f}, R² {r.R2:.2f}, WAPE {r.WAPE:.0f}%, bias {r.Bias:+.2f}."
    return None


GREETING = "Hello! I'm the AI bot of this project. Ask me which stations are free, to predict a station's demand, where cars can go, or about the models."


def answer(q, c):
    t = q.lower().strip()
    if re.fullmatch(r"(hi|hello|hey|hai|vanakkam|good (morning|evening|afternoon))\W*", t):
        return GREETING
    if re.search(r"\b(thanks|thank you|nandri)\b", t):
        return "You're welcome! Ask me anything else about the stations or the models."
    sids = [int(x) for x in re.findall(r"station\s*#?(\d+)", t)]
    m2 = re.search(r"stations?\s*#?(\d+)\s*(?:and|&|vs\.?|versus|,)\s*#?(\d+)", t)
    if m2:
        sids = [int(m2[1]), int(m2[2])]
    definition = bool(re.search(r"what is|what are|what does|define|explain|why|difference|how does|how do", t))
    if re.search(r"too full|overload|need help|which stations need|reroute|re-route|send cars|move cars|smart allocation|where should cars|where can cars|cars from", t):
        return _planner(t, c, sids)
    if re.search(r"\bfree\b|available|vacant|empty|least busy|less crowd|\bspare\b|where can i charge|where to charge|quietest station|not busy|can i charge", t) and not definition:
        return _free(t, c, sids)
    if re.search(r"compare|versus|\bvs\b", t) and len(sids) >= 2:
        return _compare(t, c, sids)
    if sids and re.search(r"best time|when should|quietest time|when to charge|least busy time|when is it quiet|avoid", t):
        return _best_time(t, c, sids[0])
    if sids and re.search(r"capacity|chargers|how many charger|rank", t) and not definition:
        return _info(c, sids[0])
    if sids and not definition:
        return _forecast(t, c, sids[0])
    mm = _model_metric(t, c)
    if mm and not re.search(r"what is|explain|how does|how do", t):
        return mm
    if re.search(r"busiest hour|peak hour|rush hour|peak time|when is it busy", t):
        return f"The busiest hour is **{fmt_h(int(c.H.kwh.idxmax()))}** and the quietest is **{fmt_h(int(c.H.kwh.idxmin()))}**."
    if re.search(r"busiest station|most popular|most used", t):
        return f"The busiest station overall is **Station {int(c.T.loc[c.T.kwh.idxmax(), 'site_id'])}** (most total kWh from April to September)."
    if re.search(r"busiest day|which day", t):
        return f"The busiest weekday is **{['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday'][int(c.W.kwh.idxmax())]}**."
    if re.search(r"how many stations|number of stations|total capacity|total chargers", t):
        return f"There are **{len(c.S)} active stations** with **{int(c.nch.sum())} chargers** and a total capacity of about **{c.cap.sum():,.0f} kWh per hour**."
    if not definition and re.search(r"predict|forecast|expected|how busy|how much demand|total demand|demand at|demand on|will be busy|crowd", t):
        return _network(t, c)
    ans = _faq(q, c)
    if ans:
        return ans
    return ("I could not match that to the stations or the models. Try adding a station number or a time, for example *demand at 6 PM*, "
            "or name a model or metric, for example *MAE of Lasso*.")
