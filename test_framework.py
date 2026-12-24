"""纯本地手算样本，无需旧项目或生产行情。"""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from config import CACHE
from evaluation import assign_groups, evaluate
from market import ADJUSTED, FLAGS, calendar, daily, flags, load_market, membership, read_day, screen
from minute import GRID, aggregate, daily_stats, load_minutes
from factors.intraday import all_support
from run import close_return, minute_dispersion


class PoolTests(unittest.TestCase):
    def setUp(self):
        self.days = pd.date_range("2025-12-30", periods=3)
        self.frame = pd.DataFrame(True, index=self.days, columns=list("ABC"))
        self.tags = {k: self.frame.astype(float) * np.nan for k in FLAGS}
        self.q = {"volume": self.frame * 10., "close": self.frame * 2.,
                  "st": ~self.frame, "halt": ~self.frame}

    def test_dynamic_membership_and_overlap(self):
        a = pd.DataFrame([["A", "A"], ["B", "C"], ["A", "D"]], index=self.days)
        b = pd.DataFrame([["B", None], ["B", "C"], ["B", "C"]], index=self.days)
        members, audit = membership(a, b, self.frame)
        self.assertEqual(members.A.tolist(), [True, False, True])
        self.assertEqual(members.C.tolist(), [False, True, True])
        self.assertEqual(audit.交集.tolist(), [0, 2, 0])
        self.assertEqual(audit.并集.tolist(), [2, 2, 4])
        self.assertEqual(audit.无行情.iloc[-1], "D")

    def test_sparse_missing_unknown(self):
        blank = self.tags["limit"]
        self.assertTrue(flags(blank, "limit", self.frame).isna().all().all())
        for bad in [blank.iloc[1:], blank.iloc[:, :-1], blank.fillna(2)]:
            with self.assertRaises(ValueError):
                flags(bad, "limit", self.frame)

    def test_conflicts_and_distinct_exclusions(self):
        self.tags["limit"].iloc[0, :2] = [1, -1]
        self.q["st"].iloc[0, 0] = True
        self.tags["halt"].iloc[0, 2] = 1
        self.q["halt"].iloc[1, 0] = True
        self.tags["st"].iloc[1, 1] = 1
        self.q["volume"].iloc[2, 0] = 0
        self.q["close"].iloc[2, 1] = np.nan
        ok, audit = screen(self.frame, self.q, self.tags)
        self.assertEqual(ok.sum(axis=1).tolist(), [0, 1, 1])
        self.assertEqual(audit.去重剔除.tolist(), [3, 2, 2])
        self.assertEqual(audit.ST冲突.tolist(), [1, 1, 0])
        self.assertEqual(audit.停牌冲突.tolist(), [1, 1, 0])

    def test_age_follows_table_even_on_day_365(self):
        first = pd.Timestamp("2024-12-31")
        self.assertEqual((self.days - first).days.tolist(), [364, 365, 366])
        self.tags["young"].iloc[:2, 0] = 1
        self.tags["young"].iloc[0, 1] = 1
        ok, _ = screen(self.frame, self.q, self.tags)
        self.assertEqual(ok.A.tolist(), [False, False, True])
        self.assertEqual(ok.B.tolist(), [False, True, True])


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.days = pd.bdate_range("2026-01-05", periods=26).delete(4)
        self.x = pd.DataFrame(np.tile(np.arange(1., 21), (25, 1)), index=self.days)
        self.op = (1 + self.x / 1000) ** np.arange(25)[:, None]
        self.op.iloc[0] = 999
        self.ok = self.x.notna()

    def test_horizons_and_arithmetic(self):
        result = evaluate(self.x, self.ok, self.op)
        self.assertEqual(result.ic.count().tolist(), [23, 19, 4])
        self.assertEqual(result.holding_ic.columns.tolist(), list(range(1, 21)))
        self.assertEqual(result.holding_ic.count().tolist(), list(range(23, 3, -1)))
        self.assertEqual(list(result.returns), [1, 5, 20])
        pd.testing.assert_frame_equal(result.ic, result.holding_ic[[1, 5, 20]])
        np.testing.assert_allclose(result.ic.mean(), 1)
        self.assertTrue(result.excess.index.equals(self.days[2:]))
        np.testing.assert_allclose(result.excess.sum(), .023 * np.arange(-9, 10, 2))
        self.assertAlmostEqual(result.returns[5].iloc[0, 0], 1.001**5 - 1)

    def test_holding_curve_fixed_next_open(self):
        rng = np.random.default_rng(17)
        op = self.op.copy()
        op[:] = rng.uniform(10, 30, op.shape)
        op.iloc[8, 0] = np.nan
        result = evaluate(self.x, self.ok, op)
        for h in range(1, 21):
            returns = op.iloc[1+h] / op.iloc[1] - 1
            paired = returns.dropna()
            expected = self.x.iloc[0][paired.index].rank().corr(paired.rank())
            self.assertAlmostEqual(result.holding_ic.iloc[0][h], expected)

    def test_benchmark_includes_missing_factor(self):
        self.x.iloc[0, -1] = np.nan
        result = evaluate(self.x, self.ok, self.op)
        self.assertAlmostEqual(result.audit.基准.iloc[0], .0105)
        self.assertAlmostEqual(result.excess.Q1.iloc[0], .0015 - .0105)

    def test_gaps_and_future_invariance(self):
        before = evaluate(self.x, self.ok, self.op)
        self.op.iloc[2, 0] = np.nan
        self.op.iloc[1, 2] = 0
        self.op.iloc[2, 3] = np.inf
        self.ok.iloc[1:] = False
        self.x.iloc[1:] *= -1
        after = evaluate(self.x, self.ok, self.op)
        for key in ("factor", "eligible", "groups"):
            pd.testing.assert_series_equal(getattr(before, key).iloc[0], getattr(after, key).iloc[0])
        self.assertTrue(after.returns[1].iloc[0, [0, 2, 3]].isna().all())
        self.assertAlmostEqual(after.excess.Q1.iloc[0], .002 - (210-1-3-4)/17000)
        self.assertTrue(after.returns[20].iloc[-1].isna().all())

    def test_future_quotes_and_members_do_not_leak(self):
        data = {"close": self.op.copy(), "volume": self.x.copy(),
                "halt": ~self.ok, "st": ~self.ok}
        tags = {k: self.x * np.nan for k in FLAGS}

        def compute():
            pool, _ = screen(self.ok, data, tags)
            return evaluate(close_return(data), pool, self.op)

        before = compute()
        data["close"].iloc[6:] *= 2
        data["volume"].iloc[6:, 5:] = 0
        self.ok.iloc[6:, :5] = False
        tags["limit"].iloc[6:] = 1
        after = compute()
        self.assertEqual(before.groups.iloc[5].count(), 20)
        for key in ("factor", "eligible", "groups"):
            pd.testing.assert_frame_equal(getattr(before, key).iloc[:6], getattr(after, key).iloc[:6])

    def test_only_three_charts_with_partial_horizons(self):
        from charts import draw
        result = evaluate(self.x.iloc[:12], self.ok.iloc[:12], self.op.iloc[:12])
        self.assertEqual(result.ic.count().tolist(), [10, 6, 0])
        self.assertEqual(result.holding_ic.count().tolist(), list(range(10, 0, -1)) + [0]*10)
        self.assertTrue(result.holding_ic.mean().loc[11:].isna().all())
        with tempfile.TemporaryDirectory(dir=CACHE) as tmp:
            draw(result, "测试", Path(tmp))
            self.assertEqual({p.name for p in Path(tmp).iterdir()},
                             {"cumulative_excess.png", "cumulative_rank_ic.png", "mean_rank_ic.png"})

    def test_ties_empty_groups_and_constants(self):
        self.x.iloc[0] = 1
        self.x.iloc[1, :4] = 3
        self.x.iloc[2, 9:] = np.nan
        groups = assign_groups(self.x)
        self.assertTrue(groups.iloc[0].eq(6).all())
        self.assertEqual(groups.iloc[1, :4].nunique(), 1)
        self.assertTrue(groups.iloc[2].isna().all())
        r = evaluate(self.x, self.ok, self.op)
        self.assertNotIn(self.days[0], r.ic.index)
        self.assertTrue(r.excess.iloc[0].dropna().index.tolist() == ["Q6"])
        self.assertTrue(evaluate(self.x, self.ok, self.op*0+1).ic.empty)

    def test_reject_axis_errors(self):
        for x in (self.x.iloc[:, ::-1], self.x.drop(self.days[4]), self.x.iloc[::-1]):
            with self.assertRaises(ValueError):
                evaluate(x, self.ok, self.op)


class MinuteTests(unittest.TestCase):
    def setUp(self):
        self.day = pd.Timestamp("2026-01-05")
        self.v = np.full(241, 100.)
        self.v[0], self.v[-3:-1] = 2000, 0
        self.frame = pd.DataFrame({"symbol": "000001.SZ", "ts": self.day+pd.to_timedelta(GRID, unit="m"),
                                   "Volume": self.v, "Close": 10., "Turnover": self.v*10})

    def test_all_support(self):
        # 集合竞价低于均价，末分钟高于均价，余下成交均在均价。
        base = self.frame.copy()
        base.loc[[0, 240], "Close"] = [9., 11.]
        inverse = base.assign(symbol="000002.SZ", Close=20 - base.Close)
        flat = self.frame.assign(symbol="000003.SZ")
        data = pd.concat([base, inverse, flat]).sample(frac=1, random_state=8)
        stats = aggregate(pa.Table.from_pandas(data), self.day).sort_index()
        self.assertEqual(stats.support_volume.tolist(), [1900., -1900., 0.])
        self.assertEqual(stats.effective_volume.tolist(), [2100., 2100., 0.])
        self.assertEqual(stats.minute_close.tolist(), [11., 9., 10.])
        stats["float_mv"] = [110., 90., 100.]
        np.testing.assert_allclose(all_support(stats), [.019, -.019, 0.])
        stats["float_mv"] = [np.nan, 0., -1.]
        self.assertTrue(all_support(stats).isna().all())

    def test_all_support_includes_zero_volume_prices(self):
        # 零成交分钟的价格拉高均值，其余所有成交都低于均价。
        base = self.frame.copy()
        base.loc[238, "Close"] = 11.
        stats = aggregate(pa.Table.from_pandas(base), self.day)
        self.assertEqual(stats.support_volume.item(), self.v.sum())
        base.loc[238, "Close"] = 10. + 1e-9
        stats = aggregate(pa.Table.from_pandas(base), self.day)
        self.assertEqual(stats.support_volume.item(), 0.)
        self.assertEqual(stats.effective_volume.item(), 0.)

    def test_grid_errors_isolated_by_stock(self):
        base = self.frame
        pieces = [base, base.iloc[1:], pd.concat([base, base.iloc[:1]]),
                  base.assign(Volume=0), base.assign(Close=np.inf), base.assign(ts=base.ts.iloc[0]),
                  base.assign(ts=base.ts+pd.Timedelta(seconds=1)), base.assign(Volume=-1)]
        data = pd.concat([t.assign(symbol=f"{i:06d}.SZ") for i, t in enumerate(pieces)])
        stats = aggregate(pa.Table.from_pandas(data.sample(frac=1, random_state=9)), self.day)
        self.assertEqual(stats.dropna().index.tolist(), ["000000.SZ"])
        self.assertAlmostEqual(stats.volume_std.dropna().item(), np.std(self.v, ddof=1))
        self.assertAlmostEqual(minute_dispersion(stats).dropna().item(), np.std(self.v, ddof=1)/self.v.sum())

    def test_cache_parameters_source_and_missing_day(self):
        with tempfile.TemporaryDirectory(dir=CACHE) as tmp:
            root = Path(tmp)
            p = root / "20260105.parquet"
            cache = root / "cache"
            pq.write_table(pa.Table.from_pandas(self.frame), p)
            cold, hit = daily_stats(p, self.day, cache)
            self.assertFalse(hit)
            hot, hit = daily_stats(p, self.day, cache)
            self.assertTrue(hit)
            pd.testing.assert_frame_equal(cold, hot, check_exact=True)
            self.assertFalse(daily_stats(p, self.day, cache, ddof=0)[1])
            pq.write_table(pa.Table.from_pandas(self.frame.iloc[:-1]), p)
            self.assertFalse(daily_stats(p, self.day, cache)[1])
            days = pd.date_range(self.day, periods=2)
            data, audit = load_minutes(days, hot.index, root, cache)
            self.assertTrue(data["volume_sum"].index.equals(days))
            self.assertTrue(data["volume_sum"].isna().all().all())
            self.assertTrue(data["support_volume"].isna().all().all())
            self.assertTrue(data["effective_volume"].isna().all().all())
            self.assertTrue(data["minute_close"].isna().all().all())
            self.assertEqual(audit.有分钟文件.tolist(), [True, False])


class PipelineTests(unittest.TestCase):
    def test_price_fixes_by_code_and_date_only(self):
        with tempfile.TemporaryDirectory(dir=CACHE) as tmp:
            root = Path(tmp)
            folder = root / "stock_adj_price"
            (folder / "data_by_date").mkdir(parents=True)
            (folder / "data_by_id").mkdir()
            days = pd.to_datetime(["2009-12-31", "2010-01-04", "2023-07-11", "2023-07-12",
                                   "2025-05-27", "2025-05-28"])
            codes = pd.Index(["000001.SZ", "000078.SZ", "000998.SZ"], name="S_INFO_WINDCODE")
            for day in days:
                t = pd.DataFrame({field: 10. for field in ADJUSTED.values()}, index=codes)
                t = t.assign(TRADE_DT=str(day.date()), S_DQ_VOLUME=5., S_DQ_AMOUNT=50.,
                             S_DQ_TRADESTATUS="交易", is_ST=False)
                if day == days[1]:
                    t.loc[codes[1], "S_DQ_ADJOPEN"] = np.nan
                t.to_pickle(folder / "data_by_date" / f"{day:%Y-%m-%d}.pickle")
            for j, code in enumerate(codes[:2]):
                t = pd.DataFrame({f: 100.*(j+1)+i+np.arange(len(days))
                                  for i, f in enumerate(ADJUSTED.values())}, index=days)
                t = t.assign(S_INFO_WINDCODE=code, is_ST=True, S_DQ_TRADESTATUS="停牌",
                             S_DQ_VOLUME=999., S_DQ_AMOUNT=999.)
                t.iloc[::-1].to_pickle(folder / "data_by_id" / f"{code}.pickle")
            q = daily(days, root)
            for i, key in enumerate(ADJUSTED):
                np.testing.assert_allclose(q[key][codes[0]], [10, 101+i, 102+i, 103+i, 104+i, 10])
                np.testing.assert_allclose(q[key][codes[1]], [10, np.nan if i==0 else 201+i,
                                                              202+i, 10, 10, 10])
                self.assertTrue(q[key][codes[2]].eq(10).all())
            self.assertTrue(q["volume"].eq(5).all().all() and q["amount"].eq(50).all().all())
            self.assertFalse((q["st"] | q["halt"]).any().any())
            disk = pd.read_pickle(folder / "data_by_date/2025-05-27.pickle")
            self.assertEqual(disk.at[codes[0], "S_DQ_ADJCLOSE"], 10.)
            path = folder / "data_by_id/000078.SZ.pickle"
            for bad in (t.drop(days[2]), t.assign(S_INFO_WINDCODE="000001.SZ"),
                        t.assign(S_DQ_ADJFACTOR=np.inf), pd.concat([t, t])):
                bad.to_pickle(path)
                with self.assertRaisesRegex(ValueError, "000078.SZ"):
                    daily(days[2:3], root)

    def test_real_layout_warmup_future_halt_and_bad_keys(self):
        with tempfile.TemporaryDirectory(dir=CACHE) as tmp:
            root = Path(tmp)
            tables = root / "local_huge_table"
            daily = root / "stock_adj_price/data_by_date"
            tables.mkdir()
            daily.mkdir(parents=True)
            dates = pd.bdate_range("2026-01-05", periods=6)
            codes = pd.Index(["000001.SZ", "600000.SH"], name="S_INFO_WINDCODE")
            for i, day in enumerate(dates):
                path = daily / f"{day:%Y-%m-%d}.pickle"
                df = pd.DataFrame(dict(TRADE_DT=str(day.date()), S_DQ_VOLUME=10., S_DQ_AMOUNT=1.,
                                       S_DQ_ADJOPEN=10+i, S_DQ_ADJCLOSE=20+i, is_ST=False,
                                       S_DQ_ADJHIGH=21+i, S_DQ_ADJLOW=9+i,
                                       S_DQ_ADJPRECLOSE=19+i, S_DQ_ADJFACTOR=1.,
                                       S_DQ_TRADESTATUS=["交易", "停牌" if i == 3 else "交易"]), index=codes)
                ordered = df.iloc[::-1] if i % 2 else df
                ordered.to_pickle(path)
            days, signals = calendar(root, dates[1], dates[2], 1)
            for name in ["hs300", "zz500"]:
                pd.DataFrame({str(signals[0].date()): [codes[0]], str(signals[1].date()): [codes[1]]}
                             ).to_pickle(tables / (name+"成分总表.pickle"))
            for name in FLAGS.values():
                pd.DataFrame(np.nan, index=signals[::-1], columns=codes).to_pickle(tables / (name+".pickle"))
            history, pool, prices, audit = load_market(days, signals, root)
            factor = close_return(history).loc[signals]
            self.assertAlmostEqual(factor.iloc[1, 1], 22/21 - 1)
            self.assertEqual(pool.iloc[:, 1].tolist(), [False, True])
            self.assertTrue(pd.isna(prices.iloc[3, 1]))
            self.assertTrue(pd.isna(evaluate(factor, pool, prices).returns[1].iloc[1, 1]))
            for bad in (pd.concat([df, df]), df.assign(TRADE_DT="2000-01-01")):
                bad.to_pickle(path)
                with self.assertRaises(ValueError):
                    read_day(path, dates[-1])


def setUpModule():
    CACHE.mkdir(exist_ok=True)


if __name__ == "__main__":
    unittest.main()
