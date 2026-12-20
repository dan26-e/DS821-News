"""Independent arithmetic checks. Run after run.py from the project directory."""
from pathlib import Path
import numpy as np
import pandas as pd

r = Path("results")
c = pd.read_csv("data/adjusted_close.csv",index_col="date")
o = pd.read_csv("data/adjusted_open.csv",index_col="date")
h = pd.read_csv("data/headlines.csv")
p = pd.read_csv(r/"predictions.csv")
d = h.merge(p,on="uid",validate="1:1")
assert d.uid.nunique()==d.url.nunique()==5041 and len(d)==5041
assert d.timestamp.str.endswith("00:00:00 UTC").all()
pan = pd.read_csv(r/"sessions.csv")
assert len(pan)==2836 and not pan.duplicated(["ticker","session"]).any()
assert set(pan.session).issubset(c.index)

# Use raw endpoint ratios, without the price transforms from market.py.
def change(s, first, last):
    return 100*np.log((last[s]/first[s])/(last.QQQ/first.QQQ))

for row in pan.itertuples():
    i = c.index.get_loc(row.session)
    before, now, after = c.iloc[i-1], c.iloc[i], c.iloc[i+1]
    opening = o.iloc[i+1]
    for v,start,end in [(row.net,before,after), (row.day0,before,now),
                        (row.day1,now,after), (row.overnight,now,opening),
                        (row.intraday,opening,after)]:
        assert np.isclose(v,change(row.ticker,start,end),atol=1e-8,rtol=0,equal_nan=True)
print("All 2,836 firm-days and the timing decomposition agree.")

early = [i for i in range(len(c)-1) if c.index[i]>="2015" and c.index[i+1]<"2018"]
assert len(early)==754
symbols = sorted(d.ticker.unique())
opens = o.shift(-1).div(c)
relative = (100*np.log(opens[symbols].div(opens.QQQ,axis=0))).abs()
limits = {s:np.percentile(relative.iloc[early][s],95) for s in symbols}
assert np.allclose(pd.Series(limits),pd.read_csv(r/"cutoffs.csv",index_col=0).cutoff)
methods = ["keywords","minilm","context"]
cases = []
for (day,s), items in d.groupby(["session","ticker"]):
    movement = relative.at[day,s]
    if pd.isna(movement):
        continue
    record = dict(day=day,ticker=s,n=len(items),jump=movement>limits[s])
    for m in methods:
        events = set(items[m])-{"other"}
        if len(events)>1:
            record[m] = "mixed"
        elif events:
            record[m] = events.pop()
        else:
            record[m] = "other"
    cases.append(record)
cases = pd.DataFrame(cases)
a,b = cases[cases.day<"2018"], cases[cases.day>="2018"]
assert (len(a),len(b))==(1681,1154)
by = {}
for m in methods:
    by[m] = {k:(1+int(g.jump.sum()))/(len(g)+2) for k,g in a.groupby(m)}
w = pd.read_csv(r/"desk_daily.csv",index_col=0)
assert len(w)==321
for day,z in b.groupby("day"):
    if len(z)==1:
        assert day not in w.index
        continue
    assert np.isclose(w.loc[day,"volume"],z.jump[z.n==max(z.n)].mean())
    assert np.isclose(w.loc[day,"random"],z.jump.mean())
    for m in methods:
        # Sort by two criteria. Enumerate winners instead of using group transforms.
        pairs = [(by[m][row[m]],row.n) for _,row in z.iterrows()]
        winners = [v==max(pairs) for v in pairs]
        assert np.isclose(w.loc[day,"pick_"+m],z.jump[winners].mean())
print("Reconstructed every firm cutoff and daily ranking from the inputs.")

# Directly resample the paired differences and check the reported percentiles.
rng = np.random.default_rng(202612)
reps = rng.multinomial(24, np.full(24,1/24), size=5000)
ci = pd.read_csv(r/"desk_intervals.csv",index_col=0)
for k in ["volume","pick_minilm","pick_keywords"]:
    gap = w.pick_context-w[k]
    blocks = [v.to_numpy() for _,v in gap.groupby(gap.index.str.slice(0,7))]
    draws = [np.mean(np.concatenate([blocks[i] for i in np.repeat(np.arange(24),x)]))
             for x in reps]
    assert np.allclose(np.percentile(draws,[2.5,97.5]),ci.loc["context_minus_"+k])
print("The paired month intervals agree with direct resampling.")

