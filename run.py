"""选择因子和信号日区间。也可直接调用 run(因子函数, 起日, 止日, ...) 。"""
import argparse

from config import BASIC
from engine import calculate, report, run, run_prepared  # 保留原有 Python 导入路径
from factors import baseline
from factors.daily import close_return
from factors.intraday import all_support, minute_dispersion
from market import calendar, load_market
from support_backtest import TITLES as SUPPORT_TITLES, prepare_support, run_support

# 统一使用最新分钟文件对应的信号截止日，详见 README 的因子回测约定。
START_DATE = "2019-01-02"
END_DATE = "2026-03-12"

# 只改下面的 FACTOR_NAMES 即可选择因子，保存后运行 python run.py。
# 单个示例：FACTOR_NAMES = ["REV20"]
# 多个示例：FACTOR_NAMES = ["SIZE", "TURN20", "BETA60"]
# 旧因子可写 "daily"（一日收益）和 "minute"（分钟成交量离散度）。
# 临时指定：python run.py REV20 VOL20  只跑这两个，不改下面的默认列表。
# 默认评测原始值。需要行业和市值中性化时加 --neutralize，并从列表去掉 SIZE。
FACTOR_NAMES = ["SIZE", "REV20", "MOM250", "VOL20", "TURN20", "BETA60"]

# 名称 -> (函数, 图表标题, 预热交易日数, 额外行情字段)
BASELINES = {
    "SIZE": (baseline.size, "SIZE 总市值对数", 0, ("total_mv",)),
    "REV20": (baseline.rev20, "REV20 短期反转", 20, ()),
    "MOM250": (baseline.mom250, "MOM250 长期动量", 250, ()),
    "VOL20": (baseline.vol20, "VOL20 收益波动率", 20, ()),
    "TURN20": (baseline.turn20, "TURN20 流通股换手率", 19, ("float_mv", "raw_close")),
    "BETA60": (baseline.beta60, "BETA60 中证 800 贝塔", 60, ("csi800_return",)),
}
EXAMPLES = {
    "ALL_SUPPORT": (all_support, "全分钟净支撑量", {"minute": True, "extra": ("float_mv",)}),
    "DAILY": (close_return, "复权收盘价一日收益", {"warmup": 1}),
    "MINUTE": (minute_dispersion, "分钟成交量标准差 / 日内总量", {"minute": True}),
}


def main(argv=None):
    parser = argparse.ArgumentParser(description="中证 800 日频因子评价")
    parser.add_argument("names", nargs="*", help="因子名（空格分隔），省略时使用 FACTOR_NAMES")
    parser.add_argument("--start", default=START_DATE)
    parser.add_argument("--end", default=END_DATE)
    parser.add_argument("--details", action="store_true", help="额外导出 CSV")
    parser.add_argument("--neutralize", action="store_true",
                        help="同时对市值和行业做中性化，再计算 Rank IC 和分组收益")
    args = parser.parse_args(argv)
    names = [n.strip().upper() for n in (args.names or FACTOR_NAMES)]
    choices = [*BASELINES, *EXAMPLES, *SUPPORT_TITLES]
    if not names or any(n not in choices for n in names):
        parser.error(f"因子列表为空或有未知名称 {names}，可选：{', '.join(choices)}")
    if len(set(names)) != len(names):
        parser.error("因子名称重复，请检查列表")
    if args.neutralize and "SIZE" in names:
        parser.error("SIZE 就是对数市值，联合中性化会消除该信号，请去掉 SIZE 或 --neutralize")

    options = {"details": args.details, "neutralize": args.neutralize}
    selected = [BASELINES[n] for n in names if n in BASELINES]
    market = None
    support = None
    for key in names:
        print(f"\n运行 {key}", flush=True)
        if key in SUPPORT_TITLES:
            # 两版都已指定唯一的中性化步骤，--neutralize 不会重复回归。
            if support is None:
                support = prepare_support(args.start, args.end)
            result = run_support(key, support, details=args.details)
        elif key in EXAMPLES:
            func, title, settings = EXAMPLES[key]
            result = run(func, args.start, args.end, name=title, **settings, **options)
        else:
            if market is None:
                warmup = max(spec[2] for spec in selected)
                extra = {field for spec in selected for field in spec[3]}
                days, signals = calendar(BASIC, args.start, args.end, warmup)
                market = load_market(days, signals, BASIC, extra=extra)
            func, title, _, _ = BASELINES[key]
            result = run_prepared(func, market, name=title, **options)
        if len(names) == 1:
            return result
        del result  # 长区间多因子运行时及时释放上一个因子的收益矩阵。


if __name__ == "__main__":
    main()
