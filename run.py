"""选择因子和信号日区间。也可直接调用 run(因子函数, 起日, 止日, ...) 。"""
import argparse

from engine import calculate, report, run  # 保留原有 Python 导入路径
from factors.daily import close_return
from factors.intraday import minute_dispersion

# 统一使用最新分钟文件对应的信号截止日，详见 README 的因子回测约定。
START_DATE = "2019-01-02"
END_DATE = "2026-03-12"


def main(argv=None):
    parser = argparse.ArgumentParser(description="中证 800 日频因子评价")
    parser.add_argument("example", choices=("daily", "minute"))
    parser.add_argument("--start", default=START_DATE)
    parser.add_argument("--end", default=END_DATE)
    parser.add_argument("--details", action="store_true", help="额外导出 CSV")
    parser.add_argument("--neutralize", action="store_true",
                        help="同时对市值和行业做中性化，再计算 Rank IC 和分组收益")
    args = parser.parse_args(argv)
    options = {"details": args.details, "neutralize": args.neutralize}

    if args.example == "daily":
        return run(close_return, args.start, args.end, name="复权收盘价一日收益",
                   warmup=1, **options)
    return run(minute_dispersion, args.start, args.end, name="分钟成交量标准差 / 日内总量",
               minute=True, **options)


if __name__ == "__main__":
    main()
