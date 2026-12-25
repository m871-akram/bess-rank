# bess-rank: learning to rank the hours for battery trading

A battery on the day-ahead market makes money by charging in the cheapest hours of tomorrow and
selling in the most expensive ones. To plan that, it doesn't matter whether 18:00 costs 210 or
230 €/MWh, only that it's one of the expensive hours. Price forecasts are usually trained and
judged on RMSE though, which cares about the price level, and a model with a good RMSE can
still get the order of two hours wrong. So I trained the same models two ways, to predict prices
or to rank the hours of each day, and compared what a simulated 1 MW / 2 MWh battery on the
German day-ahead market earns with each.

**Result:** with XGBoost, ranking earned +667 € per MW per year more than predicting prices
(+1.0%, 95% CI +285 to +1,036), closing 16% of the gap to perfect foresight. I pre-registered
this test and ran it once on a locked year. For a BiLSTM, ranking made no detectable difference.

![Cumulative profit difference, rank minus price model, test year](results/figures/fig1_cumulative_difference.png)

*Fig. 1. Extra profit from ranking, added up over the test year (2025-10-01 to 2026-09-30).
Both strategies of a pair use exactly the same forecast values, only in a different order. Most
of the BiLSTM's drop in September is a single day (2026-09-14, −108 €).*

## How I tested it

- **Data:** public hourly SMARD data (Bundesnetzagentur) for Germany-Luxembourg: day-ahead
  prices, the grid operators' load, wind and solar forecasts, and actual load. Training
  2019-01 to 2024-09, validation the year after, test 2025-10-01 to 2026-09-30.
- **No look-ahead:** the plan for day D is made at 11:00 on D-1, an hour before the auction
  closes, and the 42 features only use data available by then (one caveat, see Limitations).
  [Notebook 1](notebooks/01_data_and_features.ipynb) checks this by rebuilding the features of
  all 2,830 days from what was visible at the time.
- **Models:** XGBoost and a BiLSTM, each trained either to predict prices (squared error) or to
  rank the hours of each day (pairwise loss). Hyperparameters were picked on the validation year
  by RMSE or Spearman ρ, never by profit. In the test year every model was refitted each quarter
  with 3 seeds.
- **Fair comparison:** a ranker gives an order but no prices. So the ranked strategy takes the
  price model's values for the day and hands them out in the ranker's order. Both strategies
  then use the same numbers, and any profit difference comes from the order alone. A toy example
  with 4 hours:

  | Hour | Actual price | Price model | Ranker's order (1 = cheapest) | Ranked vector |
  |---|---|---|---|---|
  | 1 | 20 | 30 | 1 | 30 |
  | 2 | 90 | 55 | 4 | 80 |
  | 3 | 60 | 80 | 3 | 55 |
  | 4 | 40 | 45 | 2 | 45 |

  The price model swaps hours 2 and 3, the ranker doesn't, so the battery sells in hour 2
  (90 €) instead of hour 3 (60 €).
- **Battery:** each day is a small MILP solved with scipy/HiGHS: 88% round-trip efficiency, at
  most one cycle a day, 10 €/MWh degradation cost. The plan is made on the forecast and paid at
  the real prices. OR-Tools/SCIP solves every day again as a cross-check.
- **Pre-registration:** before looking at any test-year price, I committed the hypotheses, the
  decision rules and all settings (tag `prereg`). The code wouldn't load the test data without
  that lock, and the test ran exactly once (tag `confirmatory-run`), so nothing could be tuned
  after seeing the answer. GitHub shows the order: [PR #2](https://github.com/m871-akram/bess-rank/pull/2)
  with the hypotheses was merged at 08:50 UTC on 2026-10-05, and
  [PR #3](https://github.com/m871-akram/bess-rank/pull/3) with the results was opened at 09:12.
  I added the two tags later that day.
- **Error bars:** neighbouring days are correlated, so the 95% CIs come from a moving-block
  bootstrap over the 365 test days (7-day blocks, 10,000 resamples).

## Results (test year)

| Strategy | The battery plans on | Profit (€/MW/yr) | Capture | RMSE (€/MWh) |
|---|---|---|---|---|
| S-perfect | the actual prices (upper bound) | 73,181 | 100.0% | 0 |
| S-naive-1d | yesterday's prices | 60,390 | 82.5% | 47.34 |
| S-naive-7d | last week's prices | 57,936 | 79.2% | 57.46 |
| S-xgb-reg | XGBoost price forecast | 69,107 | 94.4% | 30.26 |
| S-xgb-rank | same values, in the XGBoost ranker's order | 69,774 | 95.3% | 30.01 |
| S-lstm-reg | BiLSTM price forecast | 69,864 | 95.5% | 28.50 |
| S-lstm-rank | same values, in the BiLSTM ranker's order | 69,834 | 95.4% | 28.38 |

Capture is the share of the perfect-foresight profit. The full table with risk metrics is in
[notebook 4](notebooks/04_battery_and_results.ipynb), Part II.

| Pre-registered hypothesis | Result (95% CI) | Verdict |
|---|---|---|
| H1 (the main test): ranking earns more with XGBoost | +1.83 €/day (0.78 to 2.84) | supported |
| H2: ranking keeps the RMSE within ±1% (±0.30 €/MWh) | −0.25 €/MWh (−0.37 to −0.14) | inconclusive |
| H3: ranking earns more with the BiLSTM | −0.08 €/day (−1.19 to 1.03) | inconclusive |

Checks I did afterwards (exploratory, not part of the test):

- The XGBoost gain is positive in all four quarters.
- About 0.5 €/day of it comes from unstable early stopping, mostly in the price model. With the
  tree counts fixed the gain is +1.30 €/day (0.36 to 2.36), still above zero.
- H2 is inconclusive on the good side: the ranked forecast's RMSE came out lower, and the CI
  reaches past the −1% margin.
- The BiLSTM price model already orders the hours almost as well as the XGBoost ranker, and earns
  about as much (+0.25 €/day, CI −1.14 to 1.61), so a BiLSTM ranker had little left to fix.

![Example test day: prices and both schedules](results/figures/fig2_example_day.png)

*Fig. 2. 2025-10-15, the test day where the two XGBoost strategies differ the most (+90 €), so
not a typical day. The price model expected the evening peak to be the highest, the ranker
picked the morning peak, which was the real one, so the battery sold there. Over the year the
two schedules differ on 294 of 365 days: the ranked one earns more on 178 and less on 116.*

## Is RMSE the right thing to tune on? (exploratory)

![Accuracy vs value: RMSE and within-day Spearman rho against profit](results/figures/fig3_accuracy_vs_value.png)

*Fig. 3. Validation year, all 58 fits of the hyperparameter search (triangles are rankers).
Profit tracks the within-day order (ρ +0.87) better than the RMSE (−0.59).*

Most of that comes from the rankers sitting above the price models, though. The fairer
comparison is among the XGBoost price models alone, and there it still holds: +0.77 for the
order against −0.36 for RMSE. In the other three groups (8 to 21 fits each) neither measure is
clearly ahead. So my takeaway is a modest one: when picking an XGBoost price model for a
battery, look at an order metric and not just RMSE.

## Other findings (exploratory)

Done after the test, so no verdicts. Details in notebook 4, Part III, and in
[notebook 2](notebooks/02_xgboost.ipynb) for drift and quantiles.

- Two thirds of the 11.2 €/day that S-xgb-reg leaves on the table comes from the order of the
  hours (7.6 €/day), not the price levels. The ranker's better order wins back 1.9 €/day of it,
  almost exactly the H1 gain.
- Among the ten most important features, the price levels drift a lot between training and test
  (PSI 1.05 to 1.72), the residual load forecast and its deviation from the day's mean only
  moderately (0.15 and 0.17). The within-day ranks show 0.00, but they can't drift by
  construction.
- After conformal calibration on the validation year, the 90% price interval covers 88.6% of
  test hours (85.0% before).
- Risk-averse (CVaR) schedules lose 5 to 19% of mean profit without improving the realised
  expected shortfall, so that one is a negative result.

## Databricks

To check that the result doesn't depend on my laptop, the official XGBoost test pipeline also
ran as a Databricks job on serverless compute (Free Edition). It writes four Delta tables
(features, predictions, schedules, daily profit) and logs all 24 fits to MLflow. It reproduced
every forecast exactly, so H1 came out the same.

That run used the project's old Python package. [Notebook 5](notebooks/05_databricks_pipeline.ipynb)
is the same pipeline in one notebook. I ran it on Databricks on 25 December 2026, with newer
data: all 24 fits have the same number of trees and the forecasts are identical up to 2 July 2026.
After that they differ, because SMARD had revised past loads in between, and H1 comes out at
+1.72 €/day (0.70 to 2.70).

## Running it

```bash
python -m venv .venv && source .venv/bin/activate   # Python 3.11
pip install -r requirements.txt
jupyter lab        # run notebooks 01 to 04 in order, about an hour on a laptop
```

On a Mac, XGBoost also needs `brew install libomp`.

| Notebook | What it does | Run time |
|---|---|---|
| [`01_data_and_features`](notebooks/01_data_and_features.ipynb) | downloads the SMARD data, checks it, builds the 42 features, tests for look-ahead | 6 min (5 of them the download) |
| [`02_xgboost`](notebooks/02_xgboost.ipynb) | both XGBoost models: search, test-year forecasts, variants, SHAP, drift, quantiles | 12 min |
| [`03_bilstm`](notebooks/03_bilstm.ipynb) | both BiLSTM models: search and test-year forecasts | 31 min |
| [`04_battery_and_results`](notebooks/04_battery_and_results.ipynb) | the battery, the strategies, the validation and test years (H1 to H3), the exploratory analyses | 4 min |
| [`05_databricks_pipeline`](notebooks/05_databricks_pipeline.ipynb) | the XGBoost test pipeline as one Databricks notebook | 5 min locally, 6 min on Databricks |

On Linux with the versions in `requirements.txt` (the official setup) a re-run on the same data
is exact: a fresh machine reproduced all 48 test fits. On other platforms XGBoost draws its
random samples differently, so every fit acts like a fit with another seed. The committed
notebooks ran on a Mac: the prices and the model-free strategies match the official run exactly,
H1 comes out at +1.34 €/day (0.43 to 2.28), still supported, H3 stays inconclusive and H2 even
passes. The official verdicts stand, but it's a good reminder that the CIs only cover which days
were sampled, not the randomness of training.

SMARD also revises old values. The committed notebooks use a download from 11 November 2026, and
since the official one (5 October) the actual load of July and August and the residual load of
July to September had changed. That costs H1 0.11 €/day on Databricks (see above) and less than
0.01 on my Mac. A download from 23 December, after a revision of September's loads, gives
+1.38 €/day (0.48 to 2.31) on the Mac instead of +1.34. H1 is supported every time. Notebook 1
compares the monthly totals with the November download and prints which months changed.

## Limitations

- It's a simulation: a 1 MW / 2 MWh price-taker battery whose bids are assumed to clear,
  day-ahead market only (no intraday or balancing revenue, no fees), linear degradation cost.
- The grid operators' wind and solar forecasts are only due by 18:00 on D-1, after the auction.
  I use them as a stand-in for the vendor forecasts a trader would buy. Without them both XGBoost
  strategies earn 5 to 6% less, but the gain from ranking actually grows, to +4.38 €/day (2.20
  to 6.51). The BiLSTM wasn't re-tested without them.
- No fuel or carbon prices; lagged prices carry the price level.
- Since 2025-10-01 the market clears in 15-minute steps; I average them to hours.
- One market and one test year.

## Repository

- [`notebooks/`](notebooks/): the whole pipeline, in five notebooks, and
  `smard_monthly_sums.csv`, the monthly totals of the SMARD data they ran on.
- [`results/`](results/): the official run's numbers in `official_run.json` and
  `official_daily_profit.csv`, with package versions and commits under `provenance`, plus the
  three figures. The notebooks only read it, to compare against the official run. Apart from the
  monthly totals no SMARD data is stored; notebook 1 downloads it.
- The Python package, CLI and tests that produced the official run are in the git history: tag
  `confirmatory-run` is the exact code of the test run, and c7feae1 is the last commit before the
  switch to notebooks.

---

Data: Bundesnetzagentur | SMARD.de
