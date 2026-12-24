"""运行入口与旧版调用约定。"""
import unittest
from unittest.mock import patch

import engine
import run
from factors.daily import close_return
from factors.intraday import all_support, minute_dispersion


class EntryTests(unittest.TestCase):
    def test_existing_imports(self):
        self.assertIs(run.run, engine.run)
        self.assertIs(run.calculate, engine.calculate)
        self.assertIs(run.report, engine.report)
        self.assertIs(run.close_return, close_return)
        self.assertIs(run.minute_dispersion, minute_dispersion)

    @patch("run.run")
    def test_daily_defaults(self, backtest):
        run.main(["daily"])
        backtest.assert_called_once_with(
            close_return, "2019-01-02", "2026-03-12",
            name="复权收盘价一日收益", warmup=1, details=False, neutralize=False,
        )

    @patch("run.run")
    def test_minute_options(self, backtest):
        run.main(["minute", "--start", "2026-01-05", "--end", "2026-02-02", "--details"])
        backtest.assert_called_once_with(
            minute_dispersion, "2026-01-05", "2026-02-02",
            name="分钟成交量标准差 / 日内总量", minute=True, details=True, neutralize=False,
        )

    @patch("run.run")
    def test_all_support_neutralized(self, backtest):
        run.main(["ALL_SUPPORT", "--neutralize"])
        backtest.assert_called_once_with(
            all_support, run.START_DATE, run.END_DATE, name="全分钟净支撑量",
            minute=True, extra=("float_mv",), details=False, neutralize=True,
        )

    @patch("run.run")
    def test_neutralize_cli(self, backtest):
        for example in ("daily", "minute"):
            with self.subTest(example=example):
                backtest.reset_mock()
                run.main([example, "--neutralize"])
                backtest.assert_called_once()
                self.assertIs(backtest.call_args.kwargs["neutralize"], True)
                self.assertFalse(backtest.call_args.kwargs["details"])
