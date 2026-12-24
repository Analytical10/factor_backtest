"""六个基准因子的口径、数据对齐和运行选择。"""
from contextlib import redirect_stderr
from io import StringIO
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

import run
from factors import baseline as f
from market import csi800_return


class FormulaTests(unittest.TestCase):
    def setUp(self):
        self.days = pd.bdate_range("2022-01-03", periods=252)
        self.close = pd.DataFrame({"a": np.arange(252.) + 100}, index=self.days)

    def test_price_signals_and_warmup(self):
        data = {"close": self.close, "total_mv": self.close * 100}
        expected = [(f.size, 0, np.log(35000)), (f.rev20, 20, 1 - 350 / 330),
                    (f.mom250, 250, 330 / 100 - 1),
                    (f.vol20, 20, np.std(1 / np.arange(330., 350.), ddof=1))]
        for func, start, value in expected:
            with self.subTest(func=func.__name__):
                factor = func(data)
                self.assertEqual(factor.first_valid_index(), self.days[start])
                self.assertAlmostEqual(factor.iloc[250, 0], value)
        self.close.iloc[245] = np.nan
        self.assertTrue(np.isnan(f.vol20(data).iloc[250, 0]))
        self.assertAlmostEqual(f.mom250(data).iloc[250, 0], 330 / 100 - 1)

    def test_turnover_units_and_missing(self):
        ones = self.close * 0 + 1
        data = dict(volume=ones * 10, raw_close=ones * 5, float_mv=ones * 100)
        data["volume"].iloc[0] = 0
        data["volume"].iloc[20] = np.nan
        data["float_mv"].iloc[45] = 0
        result = f.turn20(data)
        self.assertEqual(result.first_valid_index(), self.days[19])
        self.assertAlmostEqual(result.iloc[19, 0], 19 / 20 * 1000 / 200000)
        self.assertTrue(result.iloc[20:40].isna().all().all())
        self.assertAlmostEqual(result.iloc[40, 0], .005)
        self.assertTrue(np.isnan(result.iloc[45, 0]))

    def test_beta_paired_window(self):
        market = pd.Series(np.sin(np.arange(252)) / 100, index=self.days)
        close = pd.DataFrame({"a": (1 + 2 * market).cumprod(), "b": (1 - market).cumprod()})
        data = dict(close=close, csi800_return=market)
        result = f.beta60(data)
        self.assertEqual(result.first_valid_index(), self.days[60])
        np.testing.assert_allclose(result.iloc[60], [2, -1])
        close.iloc[61, 0] = np.nan
        changed = f.beta60(data)
        pd.testing.assert_frame_equal(result.iloc[:61], changed.iloc[:61])
        self.assertTrue(np.isnan(changed.iloc[61, 0]))
        self.assertAlmostEqual(changed.iloc[61, 1], -1)
        market.iloc[:] = 0
        self.assertTrue(f.beta60(data).isna().all().all())

    @patch("market.pd.read_pickle")
    def test_index_dates_and_previous_close(self, read):
        read.return_value = pd.DataFrame({"cp": ["10", "11", "12"], "pcp": ["8", "9", "0"]},
                                         index=self.days[:3])
        result = csi800_return(".", self.days[1:3])
        self.assertAlmostEqual(result.iloc[0], 11 / 9 - 1)
        self.assertTrue(np.isnan(result.iloc[1]))
        with self.assertRaises(ValueError):
            csi800_return(".", self.days[:4])


class SelectionTests(unittest.TestCase):
    @patch("run.run_prepared")
    @patch("run.load_market")
    @patch("run.calendar", return_value=("days", "signals"))
    def test_only_six_and_overrides(self, calendar, load, backtest):
        with patch.object(run, "FACTOR_NAMES", list(run.BASELINES)):
            run.main([])
        self.assertEqual([c.args[0] for c in backtest.call_args_list],
                         [f.size, f.rev20, f.mom250, f.vol20, f.turn20, f.beta60])
        self.assertTrue(all(not c.kwargs["neutralize"] for c in backtest.call_args_list))
        self.assertEqual(calendar.call_args.args[-1], 250)
        load.assert_called_once_with("days", "signals", run.BASIC,
                                    extra={"total_mv", "float_mv", "raw_close", "csi800_return"})
        backtest.reset_mock()
        with patch.object(run, "FACTOR_NAMES", ["TURN20"]):
            run.main([])
            run.main(["vol20", "REV20"])
        self.assertEqual([c.args[0] for c in backtest.call_args_list], [f.turn20, f.vol20, f.rev20])
        self.assertEqual(calendar.call_args.args[-1], 20)
        self.assertEqual(load.call_args.kwargs["extra"], set())

    @patch("run.calendar")
    def test_fail_before_loading(self, calendar):
        with redirect_stderr(StringIO()), patch.object(run, "FACTOR_NAMES", []):
            for args in ([], ["SIZE", "wrong"], ["REV20", "rev20"], ["SIZE", "--neutralize"]):
                with self.assertRaises(SystemExit):
                    run.main(args)
        calendar.assert_not_called()
