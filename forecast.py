"""Weekly-origin backtest for daily Capital Bikeshare rental counts."""
import argparse
from pathlib import Path
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from statsmodels.tools.sm_exceptions import ConvergenceWarning
from statsmodels.tsa.statespace.sarimax import SARIMAX

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "daily_rentals.csv"
VALIDATION_WEEKS, TEST_WEEKS = 12, 13
HORIZON = 7
MODELS = ["Seasonal naive", "SARIMA", "Boosted trees"]


def load_data(path=DATA):
    df = pd.read_csv(path, parse_dates=["date"]).set_index("date").sort_index()
    if df.empty or not df.index.equals(pd.date_range(df.index.min(), df.index.max())):
        raise ValueError("Expected one record per calendar day with no missing dates.")
    if df.isna().any().any() or (df.rentals < 0).any() or not df.holiday.isin([0, 1]).all():
        raise ValueError("Invalid rental count or holiday flag.")
    return df.asfreq("D")


def features(df):
    """Target dates get origin-relative history; future inputs are calendar only."""
    y = df.rentals
    angle = 2 * np.pi * (df.index.dayofyear - 1) / 365.25
    calendar = pd.DataFrame({
        "weekday": df.index.dayofweek,
        "holiday": df.holiday,
        "annual_sin": np.sin(angle),
        "annual_cos": np.cos(angle),
        "elapsed_days": (df.index - df.index[0]).days,
        "same_weekday_last_week": y.shift(7),
        "same_weekday_two_weeks_ago": y.shift(14),
    }, index=df.index.rename("date"))
    frames = []
    for h in range(1, HORIZON + 1):
        # Shift by h before computing historical summaries at the forecast origin.
        history = y.shift(h)
        x = calendar.assign(
            horizon=h,
            last_observed=history,
            mean_last_7=history.rolling(7).mean(),
            mean_last_28=history.rolling(28).mean(),
            std_last_28=history.rolling(28).std(),
        )
        frames.append(x.reset_index())
    # Preserve the original feature order so seeded tree fits stay comparable.
    columns = ["date", "horizon", "weekday", "holiday", "annual_sin", "annual_cos",
               "elapsed_days", "last_observed", "same_weekday_last_week",
               "same_weekday_two_weeks_ago", "mean_last_7", "mean_last_28", "std_last_28"]
    return pd.concat(frames, ignore_index=True)[columns].dropna()


def backtest(df):
    x = features(df)
    n = len(df)
    val_start = n - HORIZON * (VALIDATION_WEEKS + TEST_WEEKS)
    test_start = n - HORIZON * TEST_WEEKS
    records = []
    convergence_issues = 0
    for i in range(val_start, n, HORIZON):
        history = df.rentals.iloc[:i]
        dates = df.index[i:i + HORIZON]
        train = x.loc[x.date < dates[0]]
        # Select one row per target day relative to this forecast's origin.
        lead = (x.date - history.index[-1]).dt.days
        future = x.loc[x.date.isin(dates) & x.horizon.eq(lead)].sort_values("date")
        if not pd.DatetimeIndex(future.date).equals(dates):
            raise ValueError("Missing or duplicate features in the seven-day forecast window.")
        tree = HistGradientBoostingRegressor(
            max_iter=180, max_leaf_nodes=15, learning_rate=0.055,
            l2_regularization=1.0, early_stopping=False, random_state=42,
        ).fit(train.drop(columns="date"), df.rentals.reindex(train.date).to_numpy())
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            arima = SARIMAX(history, order=(1, 1, 1), seasonal_order=(1, 0, 0, 7)).fit(
                disp=False, maxiter=100
            )
        convergence_issues += any(issubclass(w.category, ConvergenceWarning) for w in caught)
        estimates = [
            history.iloc[-HORIZON:].to_numpy(), arima.forecast(HORIZON),
            tree.predict(future.drop(columns="date")),
        ]
        for name, pred in zip(MODELS, estimates):
            for h, (date, actual, forecast) in enumerate(
                zip(dates, df.rentals.loc[dates], np.maximum(0, np.asarray(pred))), 1
            ):
                records.append((history.index[-1], date, h, "validation" if i < test_start else "test",
                                name, actual, forecast))
    forecasts = pd.DataFrame(records, columns=[
        "origin", "date", "horizon", "split", "model", "actual", "forecast",
    ])
    return forecasts, convergence_issues


def metrics(rows, by=("split", "model")):
    d = rows.assign(error=rows.forecast - rows.actual)
    d = d.assign(absolute=d.error.abs(), squared=d.error.pow(2))
    m = d.groupby(list(by)).agg(days=("actual", "size"), mae=("absolute", "mean"),
        mse=("squared", "mean"), bias=("error", "mean"),
        total_error=("absolute", "sum"), total_actual=("actual", "sum"))
    m["rmse"] = np.sqrt(m.pop("mse"))
    m["wape_pct"] = 100 * m.pop("total_error") / m.pop("total_actual")
    return m[["days", "mae", "rmse", "wape_pct", "bias"]]


def evaluate(df, rows):
    scores = metrics(rows)
    champion = scores.loc["validation"].mae.idxmin()
    val = rows.query('split == "validation" and model == @champion')
    test = rows.query('split == "test" and model == @champion').copy()
    lo, hi = (val.actual - val.forecast).quantile([0.1, 0.9])
    test["lower"] = (test.forecast + lo).clip(lower=0)
    test["upper"] = test.forecast + hi
    test["covered"] = test.actual.between(test.lower, test.upper)
    test["day_type"] = np.where((test.date.dt.dayofweek >= 5) |
                                df.holiday.reindex(test.date).to_numpy().astype(bool),
                                "Weekend / holiday", "Working day")
    return scores, champion, test


def chart(test, champion, scores, path):
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False,
                         "axes.spines.right": False, "font.size": 11, "svg.fonttype": "none"})
    fig, (ax, bars) = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [3, 1]},
                                  layout="constrained")
    fig.suptitle("Capital Bikeshare · Seven-day demand outlook", fontsize=18, fontweight="bold")
    ax.fill_between(test.date, test.lower.to_numpy(), test.upper.to_numpy(), color="#64b5cd",
                    alpha=.25, label="80% nominal interval")
    ax.plot(test.date, test.actual, color="#252846", lw=1.4, label="Actual rentals")
    ax.plot(test.date, test.forecast, color="#087c82", lw=1.7, label=champion)
    ax.set(title="Held-out forecasts · October–December 2012", ylabel="Rentals per day")
    ax.legend(loc="lower left", frameon=False, ncols=2, fontsize=9)
    ax.grid(axis="y", alpha=.2)
    errors = scores.loc["test", "mae"].sort_values(ascending=False)
    bars.barh(errors.index, errors, color=["#087c82" if m == champion else "#aeb7cc" for m in errors.index])
    bars.bar_label(bars.containers[0], fmt="%.0f", padding=3)
    bars.set_xlim(0, errors.max() * 1.24)
    bars.set(title="Test MAE ↓", xlabel="Rentals per day")
    bars.grid(axis="x", alpha=.2)
    fig.savefig(path)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    df = load_data()
    rows, warnings_count = backtest(df)
    scores, champion, test = evaluate(df, rows)
    scores.to_csv(args.output_dir / "metrics.csv")
    rows.to_csv(args.output_dir / "backtest_predictions.csv", index=False)
    test.to_csv(args.output_dir / "forecast_intervals.csv", index=False)
    chart(test, champion, scores, args.output_dir / "forecast-results.svg")
    print(scores.round(2).to_string())
    print(f"\nValidation winner: {champion} | SARIMA convergence warnings: {warnings_count}/{VALIDATION_WEEKS + TEST_WEEKS}")
    print(f"Test interval coverage: {test.covered.mean():.1%}")
    print(metrics(test, ("day_type",)).round(2).to_string())
    print(metrics(test, ("horizon",)).round(2).to_string())
    worst = test.loc[(test.actual - test.forecast).abs().idxmax()]
    print(f"Largest test miss: {worst.date.date()} | actual={worst.actual:,} | forecast={worst.forecast:,.0f}")


if __name__ == "__main__":
    main()
