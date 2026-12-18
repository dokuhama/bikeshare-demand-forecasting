# Capital Bikeshare Demand Forecasting

<p align="center">
  <img src="https://img.shields.io/badge/Python-Analytics-306998?logo=python&amp;logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/Jupyter-Notebook-f37726?logo=jupyter&amp;logoColor=white" alt="Jupyter Notebook">
  <img src="https://img.shields.io/badge/Forecasting-SARIMA%20%26%20Boosted%20Trees-147c91" alt="SARIMA and boosted trees">
</p>

<p align="center"><strong>Seven-day demand forecasts from 731 days of rental activity</strong><br>From a weekly baseline to model comparison, error analysis, and a runnable batch forecast.</p>

## Table of Contents

- [About](#about)
- [Data Sources](#data-sources)
- [Project Structure](#project-structure)
- [Methodology](#methodology)
- [Key Findings](#key-findings)
- [Runbook](#runbook)
- [Notebook Guide](#notebook-guide)
- [Feedback](#feedback)

---

## About

Can a seven-day demand forecast beat simply repeating last week's rentals? This project compares three models for forecasting daily, system-wide Capital Bikeshare rentals. It tests what a team could have predicted each week using information available at the time, then examines where the best model misses. This is an independent portfolio case study, not a deployed system or work performed for Capital Bikeshare. Recorded rentals are a proxy for demand, not a measure of unmet demand or station-level staffing needs.

## Data Sources

The [UCI Bike Sharing dataset](https://doi.org/10.24432/C5W894) provides **731 days** of Capital Bikeshare rentals from January 2011 through December 2012. The bundled `daily_rentals.csv` retains the date, total rentals, and holiday flag from `day.csv`, with column names adjusted and values unchanged.

**Data credit:** Fanaee-T, H. (2013), *Bike Sharing*, UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Project Structure

```text
bikeshare-demand-forecasting/
├── forecast-analysis.ipynb   # Walkthrough of the backtest and error analysis
├── forecast.py               # Historical evaluation and chart generation
├── predict.py                # Seven-day batch forecast from a new history file
├── forecast-results.svg      # Saved test results
├── daily_rentals.csv         # Bundled historical data
├── test_forecast.py          # Data integrity and future-information checks
├── test_predict.py           # Batch forecast and invalid-input checks
├── requirements.txt          # Python dependencies
├── Dockerfile                # Container entry point
└── README.md                 # Methods, results, and run instructions
```

---

## Methodology

| Stage | Performance |
| --- | --- |
| **Validate and split** | Checked dates and rental counts. Used 556 days for initial history, 12 weeks for validation, and 13 weeks for testing. |
| **Train and compare** | The seasonal-naive baseline repeats the same day from the previous week. SARIMA models weekly seasonality. Gradient-boosted trees use recent demand, rolling summaries, forecast horizon, and known calendar features. Observed future weather and rider segments that sum to the target were excluded. |
| **Backtest in time order** | Issued seven daily predictions at each weekly forecast date. Models were refit on all observations available by that date; earlier test weeks could enter training only after their counts were observed. The model choice was based on validation MAE and did not change during testing. |
| **Evaluate errors and uncertainty** | Compared MAE, RMSE, WAPE, and signed bias. Broke out performance by lead time and day type. Estimated a nominal 80% interval using validation errors, then checked its coverage on the test period. |

---

## Key Findings

![Held-out rentals and SARIMA predictions, with test MAE across all three models](forecast-results.svg)

| Model | Validation MAE | Test MAE | Test RMSE | Test WAPE | Test bias |
| --- | ---: | ---: | ---: | ---: | ---: |
| Seasonal naive | 812 | 1,466 | 2,057 | 28.49% | +437 |
| **SARIMA** | **686** | **1,070** | 1,565 | **20.79%** | +515 |
| Boosted trees | 795 | 1,095 | **1,560** | 21.28% | +256 |

MAE, RMSE, and bias are in rentals per day. MAE is the average size of a miss; RMSE penalizes larger misses more heavily. WAPE divides total absolute error by total actual rentals. Positive bias means the model overpredicted on average.

- **SARIMA reduced test MAE by 27.0%** compared with repeating last week's demand. It had the lowest validation MAE and maintained that advantage on test MAE. Boosted trees had slightly lower test RMSE and roughly half as much overprediction, so the preferred model depends on how errors would affect the planning decision.
- **Weekends and holidays were harder to forecast.** SARIMA's average absolute error was **1,453 rentals per day** on weekends and holidays versus **882** on working days. Its largest test miss was October 29, 2012: **6,986 forecast rentals versus 22 recorded**. The rental data alone do not establish why.
- **The forecast intervals covered less than intended.** The nominal 80% interval contained the observed count on **57 of 91 test days (62.6%)**. The point forecast was useful as a baseline, but these intervals were not reliable enough to use as decision limits.

---

## Runbook

Use **Python 3.12**. From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate  # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m unittest -v
python forecast.py
```

The backtest writes scores, daily predictions, interval checks, and the chart to `outputs/`. Results can be reproduced without downloading any dataset.

**Generate the next seven daily forecasts:**

```bash
python predict.py --input daily_rentals.csv --output outputs/next-seven-days.csv
```

To forecast from new data, supply a CSV with `date` (YYYY-MM-DD) and `rentals` (nonnegative whole counts) for at least 56 consecutive days. Use the most recent completed day as the last input. The command fits the SARIMA specification selected in the historical backtest and writes dated point forecasts, not prediction intervals. The bundled example forecasts January 1–7, 2013, not current demand.

**Package as a Docker batch job:**

```bash
docker build -t bikeshare-forecast .
mkdir -p outputs
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD/outputs:/out" bikeshare-forecast python predict.py --input daily_rentals.csv --output /out/next-seven-days.csv
```

The Docker example uses a POSIX shell and writes the forecast to the local `outputs/` directory. Use an input volume to supply new rental history. No hosting service or live data feed is required for this batch workflow.

## Notebook guide

| Files | Content |
| --- | --- |
| [forecast-analysis.ipynb](forecast-analysis.ipynb) | Inspect the data, reproduce the rolling backtest, and review error by forecast horizon and day type. Install JupyterLab with `python -m pip install jupyterlab`, then launch it with `python -m jupyterlab` and run the cells in order. |
| [forecast.py](forecast.py) | Runs the historical comparison and exports metrics and charts. |
| [predict.py](predict.py) | Validates a history CSV and forecasts the next seven days. |
| [test_forecast.py](test_forecast.py) and [test_predict.py](test_predict.py) | Check input integrity, guard against using future rentals in forecasts, and verify the batch output dates. |
| [requirements.txt](requirements.txt) | Python dependencies. |

---

## Feedback

**What the results show.** SARIMA is a better starting point than last week's counts on average, but it overpredicted on the test period and missed an unusually low-demand day by thousands of rentals. The historical data cover two years in one network, so this result does not establish current performance or performance in another city.

**What I would improve.**

1. **Test signals available before the week starts.** Add archived weather forecasts, known closures, and scheduled events where available. Compare those models against the same weekly baseline without using realized future weather.
2. **Recheck uncertainty.** Calibrate intervals on more recent weeks, then report interval coverage and width on a separate test period by season, day type, and lead time.
3. **Match the metric to the decision.** If overestimating and underestimating have different costs, measure those costs before choosing a model. Use station-level inventory and trip data before treating network-wide predictions as rebalancing recommendations.

## Author

Derek Okuhama
