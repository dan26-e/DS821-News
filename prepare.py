"""Prepare the news and stock price data for DS821 using Python 3.10+ and
the standard library.

Run python prepare.py --download or python prepare.py
--raw <input_directory>.

The evaluation sample is selected without using stock returns
or model predictions.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import html
import io
import json
import re
import unicodedata
import urllib.request
import zipfile
from bisect import bisect_left
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

REVISION = "bf9189c41527198897d1af3e17b1a0095279fc45"
BASE = f"https://huggingface.co/datasets/Zihan1004/FNSPID/resolve/{REVISION}/"
FILES = {
    "news_part0.csv": ("Stock_news/All_external.csv", 400_000_000,
                       "a246047840147f181c74a973f1fa94d010bdff060de1a019cb86f8a2ffa090a8"),
    "full_history.zip": ("Stock_price/full_history.zip", 589_525_596,
                         "03da4fce7ebea90d5715ba3501773d410ae663b617027b338ef000a9955dab91"),
}
# Purposive selection of chip and equipment issuers, independent of price reactions.
FIRMS = "ADI AMAT AVGO CRUS CY KLAC LRCX MCHP MRVL MU MXIM NXPI QCOM QRVO SYNA TXN".split()
FUNDS = ["QQQ", "SOXX"]
START, END = "2015-01-01", "2019-12-31"
SEED = "DS821-FNSPID-C-v1"
# These are sampling cues. They do not determine the true labels.
SIZES = {"up_cue": 20, "down_cue": 20, "results_cue": 40, "rest": 40}

def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()

def checksum(file):
    sha = hashlib.sha256()
    with file.open("rb") as f:
        for buf in iter(lambda: f.read(1024 * 1024), b""):
            sha.update(buf)
    return sha.hexdigest()

def ensure_raw(root, download):
    for name, (key, size, expected) in FILES.items():
        dest = root / name
        if not dest.is_file() and download:
            root.mkdir(exist_ok=True, parents=True)
            req = urllib.request.Request(BASE + key)
            if name.endswith(".csv"):
                req.add_header("Range", f"bytes=0-{size-1}")
            tmp = dest.with_suffix(".part")
            with urllib.request.urlopen(req, timeout=180) as src, tmp.open("wb") as out:
                left = size
                while left > 0:
                    block = src.read(min(left, 1024 * 1024))
                    if not block:
                        break
                    out.write(block)
                    left -= len(block)
            if checksum(tmp) != expected:
                raise ValueError(f"Unexpected download for {key}. Check the pinned version and size.")
            tmp.replace(dest)
        if not dest.is_file() or dest.stat().st_size != size or checksum(dest) != expected:
            raise ValueError(f"Missing or invalid {dest}. Run with --download in a new directory.")

def save_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        w = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)

def clean(text):
    text = unicodedata.normalize("NFKC", html.unescape(text))
    return " ".join(text.split())

def read_news(root, audit):
    # The first block is ordered by ticker and ends at ZX. Skip the subsequent
    # non-Benzinga data. Check all symbols for a URL before applying the panel.
    urls, rows = defaultdict(set), []
    with (root / "news_part0.csv").open("r", encoding="utf-8-sig", newline="") as src:
        reader = csv.DictReader(src)
        for row in reader:
            link = row["Url"]
            if "benzinga.com/" not in link:
                break
            sym = row["Stock_symbol"].strip().upper()
            if not sym:
                continue
            audit["benzinga_records"] += 1
            urls[link].add(sym)
            day = row["Date"][:10]
            if sym in FIRMS and START <= day <= END and row["Article_title"].strip():
                rows.append(dict(ticker=sym, day=day, timestamp=row["Date"],
                                 title=clean(row["Article_title"]), url=link))
    audit["in_panel_before_url_screen"] = len(rows)
    out, seen = [], set()
    for r in rows:
        if len(urls[r["url"]]) != 1:
            continue
        audit["single_ticker_rows"] += 1
        key = (r["ticker"], r["day"], r["title"].casefold())
        if key in seen:
            continue
        seen.add(key)
        r["uid"] = digest("|".join(key))[:16]
        out.append(r)
    audit["headlines"] = len(out)
    audit["midnight_utc"] = sum(r["timestamp"].endswith("00:00:00 UTC") for r in out)
    assert len({r["uid"] for r in out}) == len(out)
    return out

def read_prices(root, audit):
    prices, opens = {}, {}
    with zipfile.ZipFile(root / "full_history.zip") as z:
        for s in FIRMS + FUNDS:
            v, op = {}, {}
            with z.open(f"full_history/{s}.csv") as raw:
                for row in csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8-sig")):
                    dt, px = row["date"], row["adj close"]
                    if not ("2014-12-29" <= dt <= "2020-01-06"):
                        continue
                    if not px.strip() or px.lower() == "nan":
                        audit["empty_prices_omitted"] += 1
                        continue
                    if dt in v or not (0 < float(px) < float("inf")):
                        raise ValueError(f"Invalid price {s} {dt}")
                    v[dt] = px
                    # Put open and close on the same adjustment basis.
                    # Retain close-to-close measures if the open is suspect.
                    low, high, start, end = [float(row[k])
                                             for k in ("low", "high", "open", "close")]
                    if 0 < low <= start <= high and low <= end <= high:
                        op[dt] = start * float(px) / end
                    elif START <= dt <= END:
                        audit["ohlc_inconsistent"] += 1
                        print("Omit open", s, dt, start, low, high, end)
            opens[s] = op
            prices[s] = v
    sessions = sorted(prices["QQQ"])
    core = [d for d in sessions if START <= d <= END]
    for sym, px in prices.items():
        assert all(d in px for d in core), f"Gap for {sym}"
    audit["firms"] = len(FIRMS)
    audit["sessions_2015_to_2019"] = len(core)
    return sessions, prices, opens

def attach_days(rows, sessions, prices, audit):
    for r in rows:
        # Keep calendar dates as recorded. A midnight stamp does not identify a
        # clock time. Weekend / holiday dates map forward to the next QQQ day.
        k = bisect_left(sessions, r["day"])
        if not (0 < k < len(sessions) - 1):
            raise ValueError("Insufficient benchmark sessions")
        d = sessions[k]
        r["session"] = d
        audit["moved_to_next_session"] += int(d != r["day"])
        r["valid_window"] = int(all(day in prices[s] for s in [r["ticker"]] + FUNDS
                                    for day in sessions[k-1:k+2]))
        audit["with_both_benchmarks_and_3_closes"] += r["valid_window"]
    audit["firm_sessions"] = len({(r["ticker"], r["session"]) for r in rows})
    audit["valid_firm_sessions"] = len({(r["ticker"], r["session"]) for r in rows
                                        if r["valid_window"]})

def bucket(title):
    t = title.casefold()
    if re.search(r"\bupgrad\w*", t):
        return "up_cue"
    if re.search(r"\bdowngrad\w*", t):
        return "down_cue"
    if re.search(r"\b(?:earnings?|eps|q[1-4]|[1-4]q|quarter(?:ly)?|beats?|miss(?:es|ed)?)\b", t):
        return "results_cue"
    return "rest"

def review_set(rows, audit):
    groups = defaultdict(list)
    for r in rows:
        groups[bucket(r["title"])].append(r)
    selection, stats = [], {}
    for group, n in SIZES.items():
        pool = groups[group]
        if len(pool) < n:
            raise ValueError(f"Too few observations for {group}")
        # Hash sorting is deterministic and independent of file or pandas ordering.
        pick = sorted(pool, key=lambda x: digest(SEED + "|draw|" + x["uid"]))[:n]
        stats[group] = dict(population=len(pool), drawn=n, weight=len(pool)/n)
        selection.extend(pick)
    selection.sort(key=lambda x: digest(SEED + "|shuffle|" + x["uid"]))
    keys = [dict(item=f"H{i:03}", uid=r["uid"], stratum=bucket(r["title"]),
                 weight=stats[bucket(r["title"])]["weight"])
            for i, r in enumerate(selection, 1)]
    blind = [dict(item=k["item"], ticker=r["ticker"], headline=r["title"])
             for k, r in zip(keys, selection)]
    flagged = {(r["ticker"], r["session"]) for r in selection}
    texts = {r["title"].casefold() for r in selection}
    ids = {r["uid"] for r in selection}
    for r in rows:
        r["split"] = ("review" if r["uid"] in ids else
                      "buffer" if (r["ticker"], r["session"]) in flagged or
                      r["title"].casefold() in texts else "development")
    audit["review_design"] = stats
    audit["split"] = dict(Counter(r["split"] for r in rows))
    audit["review_id"] = digest("|".join(k["uid"] for k in keys))[:12]
    return keys, blind

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path("raw"))
    parser.add_argument("--out", type=Path, default=Path("data"))
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    ensure_raw(args.raw, args.download)
    audit = Counter()
    rows = read_news(args.raw, audit)
    sessions, prices, opens = read_prices(args.raw, audit)
    attach_days(rows, sessions, prices, audit)
    keys, blind = review_set(rows, audit)
    audit["by_year"] = dict(sorted(Counter(r["day"][:4] for r in rows).items()))
    price_rows = [dict(date=d, **{s: prices[s].get(d, "") for s in FIRMS+FUNDS}) for d in sessions]
    save_csv(args.out/"adjusted_close.csv", price_rows)
    open_rows = [dict(date=d, **{s: opens[s].get(d, "") for s in FIRMS+FUNDS})
                 for d in sessions]
    save_csv(args.out/"adjusted_open.csv", open_rows)
    save_csv(args.out/"headlines.csv", rows)
    save_csv(args.out/"review_key.csv", keys)
    save_csv(args.out/"review_blind.csv", blind)
    save_csv(args.out/"development.csv", [r for r in rows if r["split"] == "development"])
    report = json.dumps(dict(audit), indent=2)
    (args.out/"audit.json").write_text(report+"\n", encoding="utf-8")
    print(report)

if __name__ == "__main__":
    main()
