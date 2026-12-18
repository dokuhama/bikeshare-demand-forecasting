# Capital Bikeshare Demand Forecasting

**Can a seven-day forecast beat last week's demand, and when should an operations team override it?**

This project uses 731 days of public Capital Bikeshare rentals to compare a seasonal baseline, SARIMA, and gradient-boosted trees. The forecast is issued once a week using only data available on that date. This is an independent portfolio case study, not a deployed system or work performed for Capital Bikeshare or Caesars. Built with AI assistance.

![Held-out demand forecasts and comparison of test MAE across three models](forecast-results.svg)

## Results

| Model | Validation MAE | Test MAE | Test WAPE | Test bias |
| --- | ---: | ---: | ---: | ---: |
| Seasonal naive | 812 | 1,466 | 28.49% | +437 |
| **SARIMA** | **686** | **1,070** | **20.79%** | +515 |
| Boosted trees | 795 | 1,095 | 21.28% | +256 |

MAE is average absolute error in rentals per day. WAPE divides total absolute error by total actual rentals. Positive bias means overprediction.

- **SARIMA cut held-out MAE by 27.0%** versus using last week's counts. It was selected on validation MAE before the final 13-week comparison. Boosted trees had slightly lower test RMSE (1,560 vs. 1,565) and less overprediction, so the model choice depends on what errors cost.
- **Weekends and holidays were harder:** SARIMA averaged 1,453 rentals/day of absolute error versus 882 on working days. On October 29, it predicted 6,986 rentals against 22 observed. The count alone does not establish why.
- **Intervals were too narrow:** a nominal 80% interval calibrated on validation residuals covered only 62.6% of held-out days. Treat SARIMA as a planning baseline, not an automated staffing recommendation. Before using it operationally, test historical weather forecasts and closure calendars, then check interval coverage by season and day type.

## How the backtest works

1. **Define the decision.** Forecast total rentals for each of the next seven days, before the week starts. System-wide counts are a planning input, not station-level inventory or evidence of staffing requirements.
2. **Use time-ordered evaluation.** The first 556 days provide initial history. The next 12 weeks (84 days) are validation; the final 13 weeks (91 days) are the held-out test. At each weekly origin, refit on all actuals available so far. Prior test weeks may enter later training windows after they are observed; model settings and the selection rule stay fixed.
3. **Compare three approaches.** Seasonal naive repeats the corresponding day from the previous week. SARIMA models weekly dependence with a seasonal period of seven. Boosted trees use origin-relative lags and rolling summaries, horizon, and known calendar features. Observed future weather and rider segments that sum to total rentals are excluded.
4. **Audit failure modes.** Compare MAE, RMSE, WAPE, and signed bias; break out errors by horizon and day type. Build an empirical interval from the validation residuals and report its out-of-sample coverage. The interval is descriptive, not a coverage guarantee.

## Run locally

Use Python 3.12. From the repository directory:

```bash
python -m venv .venv
source .venv/bin/activate  # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m unittest -v
python forecast.py
```

The script writes model scores, every prediction, the selected model's intervals, and the chart to `outputs/`. The bundled dataset means the analysis runs offline after dependency installation.

To explore interactively, install JupyterLab with `python -m pip install jupyterlab`, run `python -m jupyterlab`, and open [forecast-analysis.ipynb](forecast-analysis.ipynb). Run the cells from top to bottom; the notebook imports the same pipeline as the command-line entry point.

## Repository guide

| File | Purpose |
| --- | --- |
| `forecast-analysis.ipynb` | Walkthrough: inspect data, run the backtest, interpret results |
| `forecast.py` | Data checks, features, models, evaluation, and chart |
| `test_forecast.py` | Input check and test proving future rental counts do not alter forecast features |
| `daily_rentals.csv` | Date, system-wide rentals, and holiday indicator |
| `forecast-results.svg` | Saved visualization of the held-out results |

**Data credit:** Fanaee-T, H. (2013). [Bike Sharing](https://doi.org/10.24432/C5W894). UCI Machine Learning Repository. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). This repository includes a three-column extract of `day.csv` (renamed columns, no change to values). The original data cover 2011–2012; two years and one network do not establish performance in a different city or operating period.
