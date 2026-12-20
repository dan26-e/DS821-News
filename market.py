"""Firm-session analysis. All returns are 100 times log price differences."""
from pathlib import Path
import numpy as np
import pandas as pd
from prepare import FIRMS
from classify import CLASSES, METHODS

OUT = Path("results")
KEY = ["ticker", "session"]
EVENTS = CLASSES[:3]
RECAP = (r"\b(?:shares?|stocks?|trading|trades?|traded|higher|lower|jumps?|"
         r"surges?|rall(?:y|ies)|slid(?:e|es)|spikes?|falls?|down|up|soars?|sinks?)\b")
# Includes updates such as 'shares trading higher following a report'.
# This broad screen can also remove innocent uses of 'up' and 'down'.

def price_panel():
    c = pd.read_csv("data/adjusted_close.csv", index_col="date").sort_index()
    o = pd.read_csv("data/adjusted_open.csv", index_col="date").reindex_like(c)
    assert c.index.is_unique and (c.stack() > 0).all() and (o.stack() > 0).all()
    logc, logo = 100 * np.log(c), 100 * np.log(o)
    parts = []
    for symbol in FIRMS:
        z = pd.DataFrame(index=c.index)
        z["ticker"], z["i"] = symbol, np.arange(len(c))
        rel = logc[symbol] - logc.QQQ
        sector = logc[symbol] - logc.SOXX
        rel_open = logo[symbol] - logo.QQQ
        z["day0"] = rel.diff()
        z["day1"] = rel.shift(-1) - rel
        z["net"] = rel.shift(-1) - rel.shift(1)
        z["size"] = z.net.abs()
        z["sector"] = (sector.shift(-1) - sector.shift(1)).abs()
        z["overnight"] = rel_open.shift(-1) - rel
        z["intraday"] = rel.shift(-1) - rel_open.shift(-1)
        # Negative control ending five sessions before the event.
        z["lead_size"] = (rel.shift(5) - rel.shift(7)).abs()
        # Require both endpoints inside the common period for this diagnostic.
        z.loc[z.index < c.loc["2015-01-02":].index[7], "lead_size"] = np.nan
        z["valid"] = z[["day0", "day1", "sector"]].notna().all(axis=1)
        parts.append(z.rename_axis("session").reset_index())
    prices = pd.concat(parts, ignore_index=True)
    b = prices[prices.valid]
    assert np.allclose(b.net, b.day0 + b.day1)
    g = b.dropna(subset=["overnight", "intraday"])
    assert np.allclose(g.day1, g.overnight + g.intraday)
    return prices

def one_day(news, model):
    # A presence vector counts a given event at most once per firm and date.
    counts = pd.crosstab([news.ticker, news.session], news[model])
    flags = counts.reindex(columns=EVENTS, fill_value=0).gt(0)
    n = flags.sum(axis=1)
    tag = flags.idxmax(axis=1).where(n.eq(1), "mixed").mask(n.eq(0), "other")
    out = flags.assign(label=tag, stories=counts.sum(axis=1)).reset_index()
    return out

def event_panel(news, prices, model="context"):
    panel = prices.merge(one_day(news, model), on=KEY, how="left", validate="1:1")
    panel = panel.sort_values(["ticker", "i"])
    for k in EVENTS:
        panel[k] = panel[k].eq(True)
    panel["any_event"] = panel[EVENTS].any(axis=1)
    by_firm = panel.groupby("ticker", sort=False)
    for k in ["any_event", "earnings"]:
        panel["near_"+k] = (by_firm[k].shift(1, fill_value=False) |
                            by_firm[k].shift(-1, fill_value=False))
    # Repeated mentions need not be distinct announcements. A mixed day
    # also counts as a prior mention of each target it actually contains.
    panel["repeat5"] = False
    for kind in EVENTS:
        has = panel[kind]
        gap = panel.loc[has].groupby("ticker").i.diff()
        panel.loc[has, "repeat5"] |= gap.le(5)
    panel["year"] = panel.session.str[:4]
    panel["month"] = panel.session.str[:7]
    usable = panel.valid & panel.year.between("2015", "2019")
    # Match the volatility level of each firm and year. The reference dates
    # can have unrelated news. Avoid overlapping windows with detected events.
    ref = usable & ~panel.any_event & ~panel.near_any_event
    typical = panel.loc[ref].groupby(["ticker", "year"])["size"].median()
    panel = panel.join(typical.rename("typical"), on=["ticker", "year"])
    panel["above"] = panel["size"] - panel["typical"]
    panel["hit"] = panel["size"] >= 5
    return panel.loc[usable & panel.label.notna()].copy()

def summarize(p):
    rows = []
    for kind in CLASSES + ["mixed"]:
        a = p[p.label.eq(kind)]
        if a.empty:
            continue
        z = a[["size", "sector", "day0", "day1", "overnight", "intraday",
               "lead_size"]].abs().median().to_dict()
        rows.append(dict(label=kind, n=len(a), firms=a.ticker.nunique(),
                         mean_signed=a.net.mean(), median_signed=a.net.median(),
                         sign0=a.day0.median(), sign1=a.day1.median(),
                         share0=a.day0.gt(0).mean(), share1=a.day1.gt(0).mean(),
                         lead_n=a.lead_size.count(), high_count=a.hit.sum(),
                         positive=(a.net > 0).mean(), hit=a.hit.mean(),
                         typical=a.typical.median(), above=a.above.median(),
                         near_earnings=a.near_earnings.sum(), opens=a.overnight.count(),
                         **z))
    return pd.DataFrame(rows).set_index("label")

def bootstrap(p, draws=5000):
    """Resample all firms in a month together. Use the same draws for contrasts."""
    rng = np.random.default_rng(821)
    months = pd.period_range("2015-01", "2019-12", freq="M").astype(str)
    weights = rng.multinomial(len(months), np.full(len(months), 1/len(months)), draws)
    results = {}
    def draw_medians(d, key):
        d = d.dropna(subset=[key]).sort_values(key)
        vals = d[key].to_numpy()
        # Equivalent to replicating a row once per draw of its calendar month.
        w = weights[:, months.get_indexer(d.month)]
        cum = w.cumsum(1)
        total = cum[:, -1]
        assert total.min() > 0
        lo = (cum > ((total-1)//2)[:, None]).argmax(1)
        hi = (cum > (total//2)[:, None]).argmax(1)
        return (vals[lo] + vals[hi]) / 2
    for kind in CLASSES:
        z = p[p.label.eq(kind)]
        for field in ["size", "above", "day0", "day1"]:
            results[kind+"_"+field] = draw_medians(z, field)
    for a, b in [("earnings","downgrade"), ("earnings","upgrade"),
                 ("downgrade","upgrade"), ("earnings","other")]:
        results[a+"-"+b] = results[a+"_size"] - results[b+"_size"]
    for field in ("day0", "day1"):
        results["spread_"+field] = (results["upgrade_"+field] -
                                     results["downgrade_"+field])
    return pd.DataFrame(results).quantile([.025,.975]).T

def main():
    d = pd.read_csv("data/headlines.csv")
    pred = pd.read_csv(OUT/"predictions.csv")
    d = d.merge(pred, on="uid", validate="1:1")
    assert len(d) == 5041 and not d[METHODS].isna().any().any()
    prices = price_panel()
    b = d.merge(prices[KEY+["valid"]], on=KEY, validate="m:1")
    assert len(b) == len(d) and b.valid.eq(b.valid_window).all()
    p = event_panel(d, prices)
    assert len(p) == 2836 and not p.duplicated(KEY).any()
    p.to_csv(OUT/"sessions.csv", index=False)
    base = summarize(p)
    base.to_csv(OUT/"main.csv")
    ci = bootstrap(p)
    ci.to_csv(OUT/"intervals.csv")

    # Rebuild the whole calendar whenever the text input or classifier changes.
    keep = ~d.title.str.contains(RECAP, case=False, regex=True)
    specs = {"primary": p, "no_recaps": event_panel(d[keep], prices),
             "first5": p[~p.repeat5],
             "isolated": p[~p.near_any_event],
             "away_from_results": p[p.earnings | ~p.near_earnings],
             "no_weekends": event_panel(d[d.day.eq(d.session)], prices)}
    for m in ["keywords", "minilm"]:
        specs[m] = event_panel(d, prices, m)
    for s in FIRMS:
        specs["drop_"+s] = p[p.ticker.ne(s)]
    checks = pd.concat({k: summarize(v) for k,v in specs.items()}, names=["check"])
    checks.to_csv(OUT/"sensitivity.csv")
    # What does a broad earnings keyword actually pick up?
    q = specs["keywords"][KEY+["label"]].rename(columns={"label":"keyword_day"})
    compare = p.merge(q, on=KEY, validate="1:1")
    contrast = compare[compare.keyword_day.eq("earnings")]
    contrast.groupby("label")["size"].agg(["size","median"]).to_csv(OUT/"composition.csv")
    # Additional tables behind the timing example and concentration checks.
    for col in ["ticker", "year"]:
        p.pivot_table(index=col, columns="label", values="size",
                      aggfunc="median").to_csv(OUT/f"by_{col}.csv")
    d.merge(p[KEY+["label","size","day0","day1","overnight","intraday"]],
            on=KEY, how="left", validate="m:1").to_csv(OUT/"audit_trail.csv", index=False)
    ratings = p[p.label.isin(["upgrade", "downgrade"])]
    ratings.groupby("near_earnings")["size"].agg(["size","median"]).to_csv(
        OUT/"ratings_overlap.csv")
    pd.crosstab(d.keywords, d.reason).to_csv(OUT/"keyword_reasons.csv")
    d.groupby("ticker").size().to_csv(OUT/"headline_counts.csv", header=["n"])
    for name in ["ticker","year"]:
        med = p.groupby([name,"label"])["size"].median().unstack()
        print(name, "groups with largest single-event median for earnings",
              med[EVENTS].idxmax(axis=1).eq("earnings").sum())
    for k in ["day0", "day1"]:
        diff = base.at["upgrade","sign"+k[-1]] - base.at["downgrade","sign"+k[-1]]
        print("Signed upgrade less downgrade", k, round(diff,3))
    example = (p.ticker=="AMAT") & p.session.isin(["2018-11-15","2018-11-16"])
    print(p.loc[example, ["session","label","day0","overnight","intraday","net"]])
    # Publisher channel names are a diagnostic, never inputs to the models.
    channels = d.url.str.extract(r"benzinga\.com/([a-z/-]+)/\d")[0]
    calls = d[METHODS].eq("earnings").groupby(channels).sum()
    calls.assign(total=channels.value_counts()).to_csv(OUT/"publisher.csv")
    # Is similarity reacting to an unchanged rating and a new target?
    kept = d.title.str.contains(r"\bmaintains?\b", case=False)
    counts = d.loc[kept, METHODS].apply(pd.Series.value_counts).fillna(0).astype(int)
    counts.to_csv(OUT/"maintained.csv", index_label="event")
    print(base.round(3).to_string())
    print(ci.round(3).to_string())
    print(checks["size"].unstack().round(3).to_string())

if __name__ == "__main__":
    main()
