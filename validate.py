"""Paired language checks and agreement with a separate AI review."""
from pathlib import Path
import json
import pandas as pd
from classify import CLASSES, METHODS, classify, encoder
from prepare import digest

OUT = Path("results")
# Constructed pairs are behavioural checks. They do not estimate accuracy.
PROBES = [
    ("actual vs guidance", "Micron reports Q2 EPS $1.20 vs $1.10 est.", 0,
     "Micron sees Q2 EPS $1.20 vs $1.10 est.", 3),
    ("date vs release", "Micron to report Q2 results on Thursday", 3,
     "Micron reported Q2 results on Thursday", 0),
    ("target vs rating", "Bank maintains Hold on Micron and raises price target", 3,
     "Bank upgrades Micron to Hold and raises price target", 1),
    ("direction", "Broker upgrades Micron to Neutral", 1,
     "Broker downgrades Micron to Neutral", 2),
    ("asset", "Analyst upgrades Micron stock", 1,
     "Analyst upgrades Micron debt rating", 3),
    ("issuer", "Micron shares fall after Micron reported weak Q2 results", 0,
     "Micron shares fall after Apple reported weak Q2 results", 3),
    ("synonym", "Broker upgrades Micron to Buy", 1,
     "Broker lifts Micron to Buy", 1),
    ("negation", "Analyst downgrades Micron", 2,
     "Analyst does not downgrade Micron", 3),
    ("rating priority", "Micron reports Q2 earnings beat", 0,
     "Micron reports Q2 earnings beat but analyst downgrades Micron", 2),
    ("credit vs stock", "Fitch downgrades Micron rating", 3,
     "Broker downgrades Micron rating", 2)
]

def probes():
    tests = []
    for case, a, i, b, j in PROBES:
        for text, key in [(a,i), (b,j)]:
            tests.append((case, "MU", text, CLASSES[key]))
    z = classify(pd.DataFrame(tests, columns=["pair","ticker","title","expected"]),
                 *encoder())
    z.to_csv(OUT/"probes.csv", index=False)
    print("Both members correct")
    print(z[METHODS].eq(z.expected, axis=0).groupby(z.pair).all().sum())

def agreement():
    """Never use the 120 AI judgements as human labels or price outcomes."""
    audit = json.loads(Path("data/audit.json").read_text())
    key = pd.read_csv("data/review_key.csv")
    assert digest("|".join(key.uid))[:12] == audit["review_id"]
    scores = pd.read_csv(OUT/"predictions.csv")
    h = pd.read_csv("data/headlines.csv")
    test, dev = h[h.split.eq("review")], h[h.split.eq("development")]
    assert len(test) == 120 and set(test.uid) == set(key.uid)
    assert not set(test.title.str.casefold()) & set(dev.title.str.casefold())
    assert test.merge(dev, on=["ticker","session"]).empty
    labels = pd.read_csv("data/reference_labels.csv", encoding="utf-8-sig")
    assert len(labels)==len(key) and set(labels.item)==set(key.item)
    assert labels.label.isin(CLASSES).all() and labels.flagged.isin([0,1]).all()
    assert labels.review_id.eq(audit["review_id"]).all()
    z = key.merge(labels, on="item", validate="1:1")
    z = z.merge(test[["uid","ticker","title"]], on="uid", validate="1:1")
    z = z.merge(scores, on="uid", validate="1:1")
    assert len(z)==120
    z.to_csv(OUT/"ai_scored.csv",index=False)
    for m in METHODS:
        print(m,"matching ChatGPT",z.label.eq(z[m]).sum(),"/",len(z))
    return z

if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    probes()
    agreement()
