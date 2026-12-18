"""Issue a seven-day SARIMA forecast from contiguous daily rental history."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX

from forecast import HORIZON

MIN_HISTORY = 56


def load_history(path):
    """Validate that input is exactly one finite, nonnegative count per day."""
    frame = pd.read_csv(path, usecols=["date", "rentals"])
    frame["date"] = pd.to_datetime(frame["date"], format="%Y-%m-%d", errors="raise")
    frame["rentals"] = pd.to_numeric(frame["rentals"], errors="raise")
    frame = frame.sort_values("date").set_index("date")
    if len(frame) < MIN_HISTORY:
        raise ValueError(f"Provide at least {MIN_HISTORY} consecutive days of rental history.")
    expected = pd.date_range(frame.index[0], periods=len(frame), freq="D")
    if not frame.index.equals(expected):
        raise ValueError("Dates must be unique, consecutive, and nonmissing.")
    counts = frame["rentals"].to_numpy()
    if not np.isfinite(counts).all() or np.any(counts < 0) or np.any(counts % 1 != 0):
        raise ValueError("Rentals must be finite, nonnegative whole counts.")
    return frame["rentals"].asfreq("D")


def next_week(history):
    """Fit the same SARIMA specification selected in the historical backtest."""
    model = SARIMAX(history, order=(1, 1, 1), seasonal_order=(1, 0, 0, 7))
    fit = model.fit(disp=False, maxiter=100)
    if not fit.mle_retvals.get("converged", False):
        raise RuntimeError("SARIMA did not converge; no forecast was written.")
    predictions = fit.forecast(HORIZON)
    if not np.isfinite(predictions.to_numpy()).all():
        raise RuntimeError("SARIMA returned non-finite predictions; no forecast was written.")
    return predictions.clip(lower=0).rename("forecast_rentals").rename_axis("date")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="CSV containing date,rentals")
    parser.add_argument("--output", type=Path, required=True, help="New CSV for the predictions")
    args = parser.parse_args()
    try:
        if args.input.resolve() == args.output.resolve():
            raise ValueError("Input and output paths must differ.")
        history = load_history(args.input)
        fh = next_week(history)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        fh.to_csv(args.output, float_format="%.2f", date_format="%Y-%m-%d")
    except (OSError, ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
        parser.exit(1, f"Forecast failed: {exc}\n")
    print(f"Wrote {len(fh)} forecasts after {history.index[-1].date()} to {args.output}")


if __name__ == "__main__":
    main()
