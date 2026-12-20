"""One review slot per date. Learn category rankings on earlier dates only.

Only headline-derived information determines which issuer gets the slot.
A midnight timestamp prevents interpreting this exercise as a live strategy.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from market import KEY, one_day, price_panel, RECAP
from classify import METHODS

OUT = Path("results")
GROUPS = ["earnings", "upgrade", "downgrade", "other", "mixed"]

def build(remove_recaps=False):
    """Every valid night helps set a firm's cutoff, even without news."""
    p = price_panel().sort_values(["ticker", "i"])
    g = p.groupby("ticker")
    p["next"] = g.session.shift(-1)
    p["late"] = g.overnight.shift(-1)
    p["end"] = g.session.shift(-2)
    p = p[p.session.between("2015-01-01","2019-12-31")].copy()
    news = pd.read_csv("data/headlines.csv")
    pred = pd.read_csv(OUT/"predictions.csv")
    d = news.merge(pred, on="uid", validate="1:1")
    if remove_recaps:
        d = d[~d.title.str.contains(RECAP,case=False,regex=True)]
    for m in METHODS:
        q = one_day(d, m).rename(columns={"label":m})
        keep = KEY + [m] + (["stories"] if m=="context" else [])
        p = p.merge(q[keep], on=KEY, how="left", validate="1:1")
    return p

def mark(p, cutoff=.95, outcome="overnight"):
    """Calibration and comparison windows may not cross the year boundary."""
    endpoint = "end" if outcome=="late" else "next"
    early = p[endpoint].lt("2018-01-01") & p[outcome].notna()
    later = (p.session.ge("2018-01-01") & p[endpoint].le("2019-12-31")
             & p[outcome].notna())
    threshold = p.loc[early, outcome].abs().groupby(p.ticker).quantile(cutoff)
    pool = p.loc[(early | later) & p.context.notna()].copy()
    pool["cut"] = pool.ticker.map(threshold)
    assert pool.cut.notna().all()
    pool["tail"] = pool[outcome].abs().gt(pool.cut)
    a = pool[pool.session < "2018-01-01"].copy()
    b = pool[pool.session >= "2018-01-01"].copy()
    return threshold, a, b

def rankings(a):
    rows = []
    for m in METHODS:
        counts = a.groupby(m)["tail"].agg(["sum","size"]).reindex(GROUPS,fill_value=0)
        counts["score"] = (counts["sum"] + 1)/(counts["size"] + 2)
        rows.append(counts.rename_axis("label").assign(method=m).reset_index())
    return pd.concat(rows, ignore_index=True).set_index(["method","label"])

def choose(b, ranks):
    """Split a slot evenly across any tied winners. No future inputs."""
    d = b[b.groupby("session").ticker.transform("size") >= 2].copy()
    dt = d.session
    def equal(x):
        return x / x.groupby(dt).transform("sum")
    def largest(x):
        return x.eq(x.groupby(dt).transform("max"))
    d["random"] = equal(pd.Series(1, index=d.index))
    d["volume"] = equal(largest(d.stories))
    for m in METHODS:
        s = d[m].map(ranks.loc[m, "score"])
        assert s.notna().all()
        best = largest(s)
        d["pick_"+m] = equal(largest(d.stories.where(best)))
        # A simpler alternative favours pure earnings days and then volume.
        earn = largest(d[m].eq("earnings"))
        d["simple_"+m] = equal(largest(d.stories.where(earn)))
        if m=="context":
            d["type_only"] = equal(best)
            d["volume_first"] = equal(largest(s.where(largest(d.stories))))
    return d

POLICIES = ["random","volume","pick_keywords","pick_minilm","pick_context",
            "type_only","volume_first","simple_context","simple_keywords","simple_minilm"]

def compare(d):
    # The outcome enters scoring only after the priority weights are fixed.
    assert np.allclose(d.groupby("session")[POLICIES].sum(), 1)
    wins = d[POLICIES].mul(d["tail"],axis=0).groupby(d.session).sum()
    assert wins.to_numpy().max() <= 1.000001
    out = pd.DataFrame({"n_dates":len(wins),"n_candidates":len(d),
                        "n_tail":d["tail"].sum(),"hits":wins.sum(),
                        "precision":wins.mean(),"captured":wins.sum()/d["tail"].sum()})
    out["delta_volume"] = out.precision-out.at["volume","precision"]
    return wins, out

def intervals(wins):
    """Paired calendar-month resampling, conditional on fixed earlier scores."""
    month = wins.index.str[:7]
    n = wins.groupby(month).size()
    assert len(n) == 24
    rng = np.random.default_rng(202612)
    w = rng.multinomial(len(n),np.full(len(n),1/len(n)),size=5000)
    sim = pd.DataFrame((w @ wins.groupby(month).sum().to_numpy()) /
                       (w @ n.to_numpy())[:,None],columns=wins.columns)
    c = sim["pick_context"]
    for k in POLICIES[1:]:
        if k != "pick_context":
            sim["context_minus_"+k] = c - sim[k]
    return sim.quantile([.025,.975]).T

def diagnose(d, wins):
    """Count wins, losses and the contribution from each type of news."""
    gap = wins.rsub(wins.pick_context, axis=0)
    changed = d[POLICIES].ne(d.pick_context, axis=0).groupby(d.session).any().sum()
    pd.DataFrame(dict(better=gap.gt(1e-10).sum(),worse=gap.lt(-1e-10).sum(),
                      tied=gap.abs().le(1e-10).sum(),changed=changed)).to_csv(
        OUT/"desk_pairs.csv")
    add = (d.pick_context-d.volume)*d["tail"]
    components = d.assign(extra=add).groupby("context")
    components[["tail","volume","pick_context","extra"]].sum().to_csv(
        OUT/"desk_components.csv")
    print("Dates with at least one large move",d.groupby("session")["tail"].any().sum())

def main():
    p = build()
    limits, a, b = mark(p)
    rank = rankings(a)
    limits.rename("cutoff").to_csv(OUT/"cutoffs.csv")
    rank.to_csv(OUT/"desk_scores.csv")
    later = b.groupby("context")["tail"].agg(["sum","size","mean"])
    later.to_csv(OUT/"later_rates.csv")
    tests = {}
    for key, q, outcome in [
        ("main",.95,"overnight"), ("q90",.90,"overnight"),
        ("q975",.975,"overnight"), ("after_open",.95,"intraday"),
        ("one_night_later",.95,"late")]:
        _, _, new = mark(p,q,outcome)
        # Keep the original ranking, including for the timing checks.
        d = choose(new,rank)
        wins, table = compare(d)
        tests[key] = table
        if key == "main":
            keep = KEY + ["stories"] + METHODS + ["cut","overnight","tail"] + POLICIES
            d[keep].to_csv(OUT/"desk_choices.csv",index=False)
            wins.to_csv(OUT/"desk_daily.csv")
            intervals(wins).to_csv(OUT/"desk_intervals.csv")
            diagnose(d, wins)
            for year in ["2018","2019"]:
                _, t = compare(d[d.session.str.startswith(year)])
                tests[year] = t
    # Compare timing on identical dates as well. A missing open shifts one date.
    _, _, late = mark(p,.95,"late")
    common = set(b.session) & set(late.session)
    for name, rows in [("same_dates", b), ("same_later", late)]:
        _, tests[name] = compare(choose(rows[rows.session.isin(common)],rank))
    # The recap screen also changes which firms have news, so report its size.
    _, x, y = mark(build(remove_recaps=True))
    _, tests["no_recaps"] = compare(choose(y,rankings(x)))
    summary = pd.concat(tests,names=["test","policy"])
    summary.to_csv(OUT/"desk_results.csv")
    print(summary.precision.unstack().round(3).to_string())

if __name__ == "__main__":
    main()
