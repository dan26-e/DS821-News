"""Run from this directory. Add --encode to recompute all MiniLM decisions."""
import argparse
from pathlib import Path
import pandas as pd
import numpy as np
from classify import CUE, METHODS, bucket, classify, context, encoder
from validate import probes, agreement
import market
import desk

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encode", action="store_true")
    args = parser.parse_args()
    base = Path("results")
    base.mkdir(exist_ok=True)
    news = pd.read_csv("data/headlines.csv")
    if args.encode:
        pred = classify(news[["uid","ticker","title"]], *encoder())
        pred.drop(columns=["ticker","title"]).to_csv(base/"predictions.csv", index=False)
        probes()
    else:
        pred = pd.read_csv(base/"predictions.csv")
        assert news.uid.equals(pred.uid)
        assert pred.keywords.equals(news.title.map(bucket).map(CUE))
        calc = [context(s,t)[0] for s,t in zip(news.ticker, news.title)]
        assert calc == pred.context.tolist()
        print("Checked rules. Using saved MiniLM predictions and behavioural tests.")
    print(pred[METHODS].apply(pd.Series.value_counts))
    market.main()
    agreement()
    desk.main()
    # Recalculate from price ratios, independently of the difference code.
    p = pd.read_csv(base/"sessions.csv")
    c = pd.read_csv("data/adjusted_close.csv", index_col="date").sort_index()
    def check(row):
        prev, nxt = c.iloc[row.i-1], c.iloc[row.i+1]
        firm = nxt[row.ticker] / prev[row.ticker]
        return 100 * np.log(firm / (nxt.QQQ / prev.QQQ))
    assert np.allclose(p.apply(check, axis=1), p.net, atol=1e-9, rtol=0)
    print("Confirmed every two-session return from endpoint price ratios.")

if __name__ == "__main__":
    main()
