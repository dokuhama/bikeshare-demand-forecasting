from unittest import TestCase

import pandas as pd
from pandas.testing import assert_frame_equal

from forecast import HORIZON, features, load_data


class ForecastTests(TestCase):
    def test_dataset_has_contiguous_dates(self):
        df = load_data()
        self.assertEqual(len(df), 731)
        self.assertEqual(df.index.min(), pd.Timestamp("2011-01-01"))
        self.assertEqual(df.index.max(), pd.Timestamp("2012-12-31"))

    def test_forecast_features_ignore_targets_after_origin(self):
        df = load_data()
        origin = df.index[500]
        dates = df.index[501:501 + HORIZON]
        keys = pd.DataFrame({"date": dates, "horizon": range(1, HORIZON + 1)})
        edited = df.copy()
        edited.loc[edited.index > origin, "rentals"] = 1_000_000
        assert_frame_equal(keys.merge(features(df)), keys.merge(features(edited)))
        self.assertEqual(len(keys.merge(features(df))), HORIZON)


if __name__ == "__main__":
    import unittest
    unittest.main()
