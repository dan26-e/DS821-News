"""Restore the reference labels in H001–H120 order."""
from pathlib import Path
import json
import pandas as pd
from classify import CLASSES
digits = ( "413424244343422344444414241244413144421444434243424442434332"
              "213244444441444422243434423143444444434414444412444421444433"
)
flags = "H025 H033 H042 H051 H068 H071 H087 H089".split()
ids = pd.read_csv("data/review_blind.csv").item
version = json.loads(
    Path("data/audit.json").read_text()
)["review_id"]
assert len(digits) == len(ids) == 120
labels = [CLASSES[int(v) - 1] for v in digits]
pd.DataFrame(
    dict(
         review_id=version,
         item=ids,
         label=labels,
         flagged=ids.isin(flags).astype(int)
    )
).to_csv("data/reference_labels.csv", index=False)
