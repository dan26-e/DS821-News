"""Classify the event described for the tagged firm, using no prices or dates.

The context rules are the primary specification. The other approaches measure
how much the choice of text representation matters. No classifier trains on
review labels, and URL paths are kept for a separate diagnostic.
"""
from pathlib import Path
import re
import urllib.request
import numpy as np
import pandas as pd
from prepare import FIRMS, bucket, checksum

CLASSES = ["earnings", "upgrade", "downgrade", "other"]
METHODS = ["keywords", "minilm", "context"]
ALIAS = dict(zip(FIRMS, [
    "analog devices|analog", "applied materials|applied mat", "avago|broadcom+",
    "cirrus logic|cirrus", "cypress", "kla(?:[ -]tencor)?", "lam research|lam",
    "microchip", "marvell", "micron", "maxim", "nxp", "qualcomm", "qorvo",
    "synaptics", "texas instruments|ti"
], strict=True))
NAME = {s: re.compile(rf"\b(?:{s}|{a})\b", re.I) for s, a in ALIAS.items()}
CUE = dict(up_cue="upgrade", down_cue="downgrade",
           results_cue="earnings", rest="other")

# A target change by itself does not imply a recommendation change.
GRADE = r"(?:strong buy|buy|neutral|sell|hold|outperform|underperform|overweight|" \
        r"underweight|equal[ -]weight|market perform|sector perform)"
NONSTOCK = (r"\b(?:moody['’]?s|s&p|fitch|credit rating|debt rating|bond rating|"
            r"software upgrade|upgrade cycle|upgrad\w* (?:software|phones|devices))\b")
FORWARD = (r"\b(?:sees?|expects?|expecting|ahead of|preview\w*|to report|will|should|"
           r"guidance|forecasts?|outlook|could|may beat|bets? on|estimates? (?:cut|raised))\b")
# Financial evidence, separate from the date of the next earnings announcement.
PERIOD = r"(?:f?q[1-4]|[1-4]q|quarter(?:ly)?|fy\d{2,4})"
METRIC = r"(?:eps|earnings|sales|revenues?|rev|profit|loss)"
ACTUAL = (
    rf"\b(?:beat(?:s|ing)?|miss(?:es|ed)?) {PERIOD} {METRIC}\b|"
    rf"\b{PERIOD}\b.{{0,22}}\b{METRIC}\b.{{0,12}}(?:\$|\d|inline|in line)|"
    rf"\b{METRIC}\b.{{0,18}}(?:\$|\d).{{0,24}}\b(?:vs|beats?|miss\w*|est\w*)\b|"
    rf"\b(?:reports?|reported|posts?|posted)\b.{{0,45}}\b(?:{METRIC}|results)\b|"
    rf"\b(?:{PERIOD}|{METRIC})\b.{{0,22}}\b(?:beats?|miss(?:es|ed)?)\b|"
    r"\b(?:beats?|miss(?:es|ed)?) (?:on |analyst )?(?:earnings|eps|estimates)\b|"
    rf"\b(?:strong|weak|solid|record|better-than-expected|worse-than-expected|"
    rf"mixed|downbeat|upbeat) (?:{PERIOD} )?(?:earnings|results)\b"
)

def context(symbol, headline):
    """Return a label and an auditable reason for the decision."""
    if not NAME[symbol].search(headline):
        return "other", "no issuer match"
    t = headline.lower()
    if re.search(r"\b(?:option[s]? alert|calls? sweep|puts? sweep|traded vs .*oi)\b", t):
        return "other", "options"
    if re.search(NONSTOCK, t):
        return "other", "non-equity"
    up = re.search(rf"\b(?:upgrad\w*|(?:rais|boost)\w*.{{0,40}} to {GRADE})\b", t)
    down = re.search(rf"\b(?:downgrad\w*|(?:cut|lower)\w*.{{0,40}} to {GRADE})\b", t)
    if up and down:
        return "other", "conflict"
    if up or down:
        return ("upgrade" if up else "downgrade"), "recommendation"
    # For results, screen out sector news and possible peer spillovers.
    if re.search(r"\b(?:in sympathy|dramexchange|industrywide|sectorwide)\b", t):
        return "other", "peer or industry"
    if any(v != symbol and alias.search(headline) for v, alias in NAME.items()):
        return "other", "ambiguous issuer"
    # Look for results before the first forward-looking clause.
    lead = re.split(FORWARD, t, maxsplit=1)[0]
    if re.search(ACTUAL, lead):
        return "earnings", "realised result"
    # Allow a stated surprise even after a separate guidance clause.
    if re.search(r"\b(?:earnings|eps|sales) (?:beat|miss)\b", t) and not re.search(
            r"\b(?:preview|expect\w*|bets?|possible|could|may|predict\w*)\b", t):
        return "earnings", "stated surprise"
    return "other", "no completed action"

# Four descriptions per class. These are authoring prompts, not labelled news.
DESCRIPTIONS = [
    ["The company reported quarterly earnings and sales versus analyst estimates.",
     "The company Q3 adjusted EPS $1.25 beats estimates, revenue $2 billion.",
     "The company missed earnings expectations in its latest quarter.",
     "The company posted better than expected financial results."],
    ["An analyst upgrades the company to Buy and raises the target.",
     "A broker upgraded the company from Sell to Hold.",
     "The company is upgraded to Outperform by a bank.",
     "The company shares rise after an analyst upgrade."],
    ["An analyst downgrades the company to Sell and cuts the target.",
     "A broker downgraded the company from Buy to Hold.",
     "The company is downgraded to Underperform by a bank.",
     "The company shares fall after an analyst downgrade."],
    ["A broker initiates coverage or maintains a rating and changes its price target.",
     "The company sees future EPS and sales guidance ahead of its earnings report.",
     "The company option alert calls sweep with earnings scheduled next month.",
     "The company announces business news, a deal or a product development."]
]
REV = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
HUB = f"https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/{REV}/"

def encoder():
    """Fetch the pinned MiniLM tokenizer and ONNX weights on first use."""
    from tokenizers import Tokenizer
    import onnxruntime as rt
    Path("model").mkdir(exist_ok=True)
    for name, sha in [
        ("tokenizer.json", "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037"),
        ("onnx/model.onnx", "6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452")
    ]:
        dest = Path("model") / Path(name).name
        if not dest.exists():
            urllib.request.urlretrieve(HUB + name, dest)
        if checksum(dest) != sha:
            raise ValueError(f"Check model file {dest}")
    tok = Tokenizer.from_file("model/tokenizer.json")
    tok.enable_truncation(max_length=256)
    tok.enable_padding()
    settings = rt.SessionOptions()
    settings.intra_op_num_threads = 4
    net = rt.InferenceSession("model/model.onnx", settings, providers=["CPUExecutionProvider"])
    return tok, net

def embed(texts, tok, net):
    """Mean-pool non-padding tokens and put each vector on the unit sphere."""
    chunks = []
    for pos in range(0, len(texts), 32):
        rows = tok.encode_batch(texts[pos:pos+32])
        tokens = np.array([r.ids for r in rows], dtype=np.int64)
        mask = np.array([r.attention_mask for r in rows], dtype=np.int64)
        inputs = dict(input_ids=tokens, attention_mask=mask,
                      token_type_ids=np.zeros_like(tokens))
        states = net.run(None, inputs)[0]
        v = (states * mask[:, :, None]).sum(1) / mask.sum(1, keepdims=True)
        chunks.append(v / np.linalg.norm(v, axis=1, keepdims=True))
    return np.vstack(chunks)

def classify(d, tok, net):
    """No fitted thresholds. Take the nearest of 16 prototype sentences."""
    out = d.copy()
    rows = list(zip(d.ticker, d.title))
    out["keywords"] = d.title.map(bucket).map(CUE)
    out["context"], out["reason"] = zip(*(context(s, t) for s, t in rows))
    masked = [NAME[s].sub("the company", t) for s, t in rows]
    labels = embed(sum(DESCRIPTIONS, []), tok, net)
    sim = embed(masked, tok, net) @ labels.T
    scores = sim.reshape(len(d), 4, 4).max(2)
    out["minilm"] = np.array(CLASSES)[scores.argmax(1)]
    out["margin"] = np.diff(np.sort(scores, axis=1)[:, -2:]).ravel()
    return out

if __name__ == "__main__":
    Path("results").mkdir(exist_ok=True)
    news = pd.read_csv("data/headlines.csv")
    pred = classify(news[["uid", "ticker", "title"]], *encoder())
    pred.drop(columns=["title", "ticker"]).to_csv("results/predictions.csv", index=False)
    print(pred[METHODS].apply(pd.Series.value_counts))
