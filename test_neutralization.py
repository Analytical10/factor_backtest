"""截面回归与缺失处理。"""
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from engine import calculate
from evaluation import assign_groups
from neutralization import adjust_factor, neutralize


class NeutralizationTests(unittest.TestCase):
    def setUp(self):
        self.score = pd.DataFrame([[2., 3., 5., 7., 11., 13., 17., 19., np.nan]])
        self.cap = pd.DataFrame([[9., 2., 4., 3., 8., 5., 0., 12., 6.]])
        self.industry = pd.DataFrame([[1., 1., 1., 2., 2., 2., 2., np.nan, 1.]])

    def test_joint_vs_ols(self):
        value, audit = neutralize(self.score, cap=self.cap, industry=self.industry)
        x = np.column_stack([np.ones(6), [0, 0, 0, 1, 1, 1], np.log(self.cap.iloc[0, :6])])
        y = self.score.iloc[0, :6].to_numpy()
        np.testing.assert_allclose(value.iloc[0, :6], y - x @ np.linalg.lstsq(x, y, rcond=None)[0],
                                   atol=1e-12)
        self.assertTrue(value.iloc[0, 6:].isna().all())
        self.assertLess(audit.abs_log_cap_corr.iloc[0], 1e-12)
        self.assertLess(audit.max_abs_group_mean.iloc[0], 1e-12)

    def test_collinear_size_and_industry(self):
        group = self.industry
        a, _ = neutralize(self.score, industry=group, cap=group * 10)
        expected = np.array([2., 3., 5., 7., 11., 13., 17.])
        expected[:3] -= expected[:3].mean()
        expected[3:] -= expected[3:].mean()
        np.testing.assert_allclose(a.iloc[0, :7], expected, atol=1e-12)

    def test_empty_perfect_fit_and_alignment(self):
        a, _ = neutralize(np.log(self.cap.where(self.cap > 0)), cap=self.cap, industry=self.industry)
        self.assertTrue(a.isna().all().all())
        b, _ = neutralize(self.score * np.nan, industry=self.industry, cap=self.cap)
        self.assertTrue(b.isna().all().all())
        with self.assertRaises(ValueError):
            neutralize(self.score, cap=self.cap.iloc[:, ::-1], industry=self.industry)

    @patch("neutralization.load_industry")
    @patch("neutralization.table")
    def test_joint_inputs(self, read_cap, read_industry):
        eligible = self.score.notna()
        read_cap.return_value = self.cap
        read_industry.return_value = self.industry.iloc[:, :8]
        value, _ = adjust_factor(self.score, eligible, None, None)
        read_cap.assert_called_once()
        read_industry.assert_called_once()
        self.assertEqual(value.shape, self.score.shape)
        self.assertTrue(value.iloc[0, 6:].isna().all())
        self.assertTrue(value.iloc[0, :6].notna().all())

    @patch("neutralization.load_industry")
    @patch("neutralization.table")
    def test_residual_before_rank_ic_and_grouping(self, read_cap, read_industry):
        days = pd.bdate_range("2025-01-02", periods=23)
        codes = pd.Index(range(14))
        signal = days[1:2]
        eligible = pd.DataFrame(True, index=signal, columns=codes)
        eligible.iloc[0, -1] = False
        rng = np.random.default_rng(1)
        raw = pd.DataFrame(rng.normal(size=(2, 14)), index=days[:2], columns=codes)
        prices = pd.DataFrame(rng.uniform(1, 2, (23, 14)), index=days, columns=codes)
        cap = np.arange(2., 15.)
        industry = np.arange(13) % 2
        read_cap.return_value = pd.DataFrame([cap], index=signal, columns=codes[:-1])
        read_industry.return_value = pd.DataFrame([industry + 1], index=signal, columns=codes[:-1])
        plain = calculate(lambda d: d["close"], {"close": raw}, eligible, prices,
                          pd.DataFrame(index=signal))
        pd.testing.assert_frame_equal(plain.factor, raw.loc[signal])
        read_cap.assert_not_called()
        read_industry.assert_not_called()
        r = calculate(lambda d: d["close"], {"close": raw}, eligible, prices,
                      pd.DataFrame(index=signal), neutralize=True)
        x = np.column_stack([np.ones(13), industry, np.log(cap)])
        y = raw.iloc[1, :-1].to_numpy()
        residual = y - x @ np.linalg.lstsq(x, y, rcond=None)[0]
        expected = pd.DataFrame([np.r_[residual, np.nan]], index=signal, columns=codes)
        pd.testing.assert_frame_equal(r.factor, expected, atol=1e-12)
        pd.testing.assert_frame_equal(r.groups, assign_groups(expected))
        for n in (1, 5, 20):
            ret = prices.iloc[2+n] / prices.iloc[2] - 1
            ic = expected.iloc[0].rank().corr(ret.iloc[:-1].rank())
            self.assertAlmostEqual(r.ic.loc[signal[0], n], ic)
