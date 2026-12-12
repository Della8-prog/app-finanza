import unittest

import numpy as np
import pandas as pd

from etf_logic import (
    FEATURE_COLUMNS,
    analyze_close,
    annual_return,
    build_feature_frame,
    signal_label,
)


def synthetic_close(days=260, seed=42):
    rng = np.random.default_rng(seed)
    returns = rng.normal(0.0004, 0.01, days)
    prices = 100 * np.cumprod(1 + returns)
    index = pd.bdate_range("2025-01-01", periods=days)
    return pd.Series(prices, index=index)


class TestEtfLogic(unittest.TestCase):
    def test_features_are_relative_not_price_levels(self):
        frame = build_feature_frame(synthetic_close())
        self.assertEqual(list(frame.columns), FEATURE_COLUMNS + ["target"])
        # Nessuna feature deve avere la scala del prezzo (~100).
        self.assertTrue((frame[FEATURE_COLUMNS].abs() < 1).all().all())

    def test_target_is_next_day_return(self):
        close = synthetic_close()
        frame = build_feature_frame(close)
        expected = close.pct_change().shift(-1)
        pd.testing.assert_series_equal(
            frame["target"], expected.loc[frame.index], check_names=False
        )

    def test_analyze_close_reports_backtest(self):
        result = analyze_close(synthetic_close())
        self.assertIn("prediction", result)
        self.assertGreater(result["backtest_days"], 0)
        self.assertTrue(0 <= result["backtest_accuracy"] <= 1)
        self.assertTrue(0 <= result["baseline_accuracy"] <= 1)

    def test_insufficient_data_raises(self):
        with self.assertRaises(ValueError):
            analyze_close(synthetic_close(days=30))

    def test_annual_return_and_signal(self):
        close = pd.Series([100.0, 110.0])
        self.assertAlmostEqual(annual_return(close), 10.0)
        self.assertIn("positivo", signal_label(0.01))
        self.assertIn("debole", signal_label(0.001))
        self.assertIn("negativo", signal_label(-0.01))


if __name__ == "__main__":
    unittest.main()
