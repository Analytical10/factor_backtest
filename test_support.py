"""全分钟净支撑量变体的截面、阈值和回归顺序。"""
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

import run
from factors.intraday import f3, f6
from support_backtest import support_inputs, support_score


class SupportTests(unittest.TestCase):
    def test_effective_turnover_and_common_sample(self):
        def frame(row):
            return pd.DataFrame([row], dtype=float)

        # 前四只的有效换手率为 0、1%、1%、2%，其余分别因入池、行业、市值、行情缺失剔除。
        data = dict(float_mv=frame([10, 10, 20, 10, 10, 10, 10, 10]),
                    minute_close=frame([10] * 8),
                    support_volume=frame([0, 50, -200, 100, 1, 1, 1, np.nan]),
                    effective_volume=frame([0, 100, 200, 200, 1, 1, 1, np.nan]),
                    total_mv=frame([20, 20, 30, 20, 20, 20, 0, 20]))
        eligible = frame([1, 1, 1, 1, 0, 1, 1, 1]).astype(bool)
        industry = frame([1, 1, 1, 2, 1, np.nan, 1, 1])
        raw, p, _, _ = support_inputs(data, eligible, industry)
        np.testing.assert_allclose(raw.iloc[0, :4], [0, .005, -.01, .01])
        np.testing.assert_allclose(p.iloc[0, :4], [.25, .625, .625, 1.])
        self.assertTrue(raw.iloc[0, 4:].isna().all())
        self.assertTrue(raw.notna().equals(p.notna()))

    def test_f3_tail_boundary_and_sign(self):
        raw = pd.DataFrame([[2., 2., 2., 2., -2., 0., np.nan]])
        p = pd.DataFrame([[.5, .8, .9, 1., .95, 1., np.nan]])
        np.testing.assert_allclose(f3(raw, p).iloc[0], [2, 2, np.sqrt(2), 0, -2, 0, np.nan])

    def test_f6_thresholds_and_ties(self):
        residual = pd.DataFrame([list(range(1, 11)) + [np.nan],
                                 [1, 1, 2] + [np.nan] * 8])
        p = pd.DataFrame([[.1, .2, .3, .4, .5, 1., .6, .7, .8, .9, np.nan],
                          [.2, .7, .9] + [np.nan] * 8])
        out = f6(residual, p)
        np.testing.assert_allclose(out.iloc[0], [.1, .2, .3, .4, .5, .6, .7, .8, .9, .8, np.nan])
        np.testing.assert_allclose(out.iloc[1, :3], [.5, .5, .8])

    def test_order_against_direct_ols(self):
        raw = pd.DataFrame([[2., 6., -4., 1., 4., -3., 5., 1., 9., 8.]])
        p = pd.DataFrame([np.arange(1, 11) / 10])
        cap = pd.DataFrame([[21., 33., 54., 13., 20., 41., 66., 39., 48., 51.]])
        industry = pd.DataFrame([[1] * 5 + [2] * 5])
        x = np.column_stack([np.ones(10), industry.iloc[0] == 2, np.log(cap.iloc[0])])

        def residual(y):
            return y - x @ np.linalg.lstsq(x, y, rcond=None)[0]

        y = raw.iloc[0].to_numpy().copy()
        r = pd.Series(residual(y)).rank(pct=True).to_numpy(copy=True)
        r[8:] -= .5 * np.maximum(0, r[8:] - .6)
        np.testing.assert_allclose(support_score("F6", raw, p, cap, industry).iloc[0], r)
        y[8:] = [9 / np.sqrt(2), 0]
        np.testing.assert_allclose(support_score("F3", raw, p, cap, industry).iloc[0], residual(y))

    @patch("run.run_support")
    @patch("run.prepare_support")
    def test_cli_shares_inputs(self, prepare, backtest):
        run.main(["f3", "F6", "--neutralize"])
        prepare.assert_called_once_with(run.START_DATE, run.END_DATE)
        self.assertEqual([c.args[0] for c in backtest.call_args_list], ["F3", "F6"])
        for call in backtest.call_args_list:
            self.assertIs(call.args[1], prepare.return_value)
            self.assertEqual(call.kwargs, {"details": False})
