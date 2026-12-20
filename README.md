# Which chip stock needs attention?

Can the type of news help a fund choose one stock to review per day? The study compares three ways of classifying 5,041 Benzinga headlines for 16 Nasdaq chip and equipment companies in FNSPID, 2015–2019. It tests the choices against observed overnight stock movements relative to QQQ.

## Run the project

Use Python 3.12. Extract the ZIP and open the folder containing this file in PyCharm. Create a virtual environment using requirements.txt. Run run_all.py with that interpreter. The equivalent terminal commands from the project directory are

```bash
python -m pip install -r requirements.txt
python run_all.py
```

The first run downloads about 1.08 GB of news, prices and MiniLM files from Hugging Face. The scripts verify file hashes and reuse those files on later runs. No API key, account or GPU is needed. The scripts write local files to raw/, model/, data/ and results/. A new run replaces earlier generated outputs in those folders. Keep Python assertions enabled for the checks.

## Reproduce each step separately

The launcher executes these four commands in order.

```bash
python prepare.py --download
python restore.py
python run.py --encode
python verify.py
```

1. **prepare.py** reads the first Benzinga block in the source news, removes duplicates and ambiguous URLs, and matches dates to trading sessions. It creates a review sample of 120 headlines and excludes another 224 related headlines from development. For existing inputs, place the first 400,000,000 bytes of Stock_news/All_external.csv in raw/news_part0.csv and the full Stock_price/full_history.zip in raw/full_history.zip.
2. **restore.py** restores the 120 reference labels and eight uncertainty flags in shuffled headline order to data/reference_labels.csv. ChatGPT proposed the labels and the author reviewed them manually. Agreement on this selected sample does not estimate overall accuracy. The labels play no role in picking firms or scoring the market outcomes.
3. **run.py** calls **classify.py** for keywords, MiniLM and context rules, **validate.py** for language checks, **market.py** for price windows and **desk.py** for ranking, tie handling and 5,000 paired month resamples. Once the first run has completed, running `python run.py` reuses saved MiniLM predictions and recalculates the analysis offline.
4. **verify.py** independently checks the price changes, company cutoffs, daily choices and uncertainty intervals.

## Check the results

A hit occurs when the absolute difference between the company and QQQ overnight log returns exceeds that company's 2015–2017 95th percentile. A single category score is learned across companies for each category and classifier in 2015–2017. On each of 321 competing dates in 2018–2019, each method distributes one selection over the eligible stocks. Equal sharing of unresolved ties explains fractional hit counts.

| Selection method | Expected hits | Hit rate |
| --- | ---: | ---: |
| Context rules | 94.48 | 29.4% |
| Keywords | 91.11 | 28.4% |
| MiniLM | 89.78 | 28.0% |
| Headline count | 78.34 | 24.4% |
| Random choice | 55.41 | 17.3% |

The main comparison has 1,031 candidates and 178 unusually large movements. The context rules gained 5.03 percentage points over headline count. The paired 95% month-bootstrap interval was 2.69 to 7.49 points. The corresponding intervals against keywords and MiniLM include zero.

| Report item | Files in results/ |
| --- | --- |
| Figure 1 and Table 3 | desk_results.csv and desk_intervals.csv |
| Table 1 | desk_scores.csv and later_rates.csv |
| Table 2 | predictions.csv, ai_scored.csv and probes.csv |
| Figure 2 and the Qualcomm example | desk_choices.csv and audit_trail.csv |
| Contributions by category | desk_components.csv and desk_pairs.csv |
| Appendix B | main.csv, sensitivity.csv and desk_results.csv |

The CSV files reproduce the values in the paper. The paper's graphical layout was prepared separately. All news timestamps in this subset are midnight UTC. The analysis is retrospective and cannot establish the exact time a headline became available, a causal effect or trading profitability.

## Sources and attribution

- [FNSPID, Dong, Fan and Peng (2024)](https://huggingface.co/datasets/Zihan1004/FNSPID/tree/bf9189c41527198897d1af3e17b1a0095279fc45). The scripts filter and transform news and price records for non-commercial research under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). The original Benzinga URLs are retained in the locally generated data.
- [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41), tokenizer and ONNX model.
- [Christian Vedel, News and Market Sentiment Analytics](https://github.com/christianvedels/News_and_Market_Sentiment_Analytics/tree/383b571581e8f20609e895a2fa8636ca8198c53d). The analysis adapts the course examples on embeddings and benchmark-relative returns.
- ChatGPT and Codex assisted with research design, coding, verification, visualisation and drafting. The paper provides the full references and disclosure.
