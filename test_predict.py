from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np
import pandas as pd

from predict import load_history, next_week


class PredictTests(TestCase):
    def setUp(self):
        self.source = Path(__file__).with_name("daily_rentals.csv")

    def test_outputs_seven_future_dates_and_finite_counts(self):
        history = load_history(self.source)
        forecast = next_week(history)
        expected = pd.date_range(history.index[-1] + pd.Timedelta(days=1), periods=7)
        self.assertTrue(forecast.index.equals(expected))
        self.assertTrue(np.isfinite(forecast).all())
        self.assertTrue((forecast >= 0).all())

    def test_rejects_history_with_missing_days_or_invalid_counts(self):
        original = pd.read_csv(self.source)
        cases = (original.drop(index=100), original.assign(rentals=np.nan), original.assign(rentals=-1))
        with TemporaryDirectory() as directory:
            data = Path(directory) / "input.csv"
            for frame in cases:
                with self.subTest(rows=len(frame), first_value=frame.rentals.iloc[0]):
                    frame.to_csv(data, index=False)
                    with self.assertRaises(ValueError):
                        load_history(data)
