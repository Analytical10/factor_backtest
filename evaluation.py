"""只用 T 日信息定组，未来价格仅用于计算收益。"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from market import check_axes

REPORT_HORIZONS = (1, 5, 20)


@dataclass
class Result:
    factor: pd.DataFrame
    eligible: pd.DataFrame
    groups: pd.DataFrame
    ic: pd.DataFrame
    excess: pd.DataFrame
    returns: dict
    audit: pd.DataFrame
    holding_ic: pd.DataFrame


def assign_groups(score):
    count = score.count(axis=1)
    rank = score.rank(axis=1, method="average")
    return np.floor(rank.sub(.5).div(count.where(count >= 10), axis=0) * 10) + 1


def evaluate(factor, eligible, prices):
    """prices 为含后续结算日的可交易复权开盘价，另两张表仅含连续信号日。"""
    check_axes(prices)
    days = factor.index
    if len(days) == 0 or not days.equals(prices.loc[days[0]:days[-1]].index):
        raise ValueError("信号日须是行情日历的连续区间")
    check_axes(factor, eligible, prices.loc[days])
    factor = factor.where(np.isfinite(factor))
    score = factor.where(eligible)
    groups = assign_groups(score)
    op = prices.where(np.isfinite(prices) & prices.gt(0))
    buy = op.shift(-1).loc[days]
    ic, returns = {}, {}
    audit = pd.DataFrame({"有效因子": score.count(axis=1)}, index=days)
    for n in range(1, 21):
        ret = op.shift(-1-n).loc[days] / buy - 1
        ret = ret.where(np.isfinite(ret))
        future = ret.where(eligible)
        valid = score.notna() & future.notna()
        # 只保留原来三个期限的全市场收益矩阵和诊断明细。
        if n in REPORT_HORIZONS:
            returns[n] = ret
            audit[f"配对{n}日"] = valid.sum(axis=1)
        x = score.where(valid).rank(axis=1)
        y = future.where(valid).rank(axis=1)
        varying = x.max(axis=1).gt(x.min(axis=1)) & y.max(axis=1).gt(y.min(axis=1))
        ic[n] = x.corrwith(y, axis=1).where(varying)
        if n == 1:
            means = pd.DataFrame({f"Q{i}": future.where(groups.eq(i)).mean(axis=1)
                                  for i in range(1, 11)})
            audit["基准"] = future.mean(axis=1)
            sell = op.index.to_series().shift(-2).loc[days]
            excess = means.sub(audit["基准"], axis=0).set_axis(pd.DatetimeIndex(sell))
            excess = excess[excess.index.notna()].dropna(how="all")
    holding_ic = pd.DataFrame(ic).dropna(how="all")
    report_ic = holding_ic[list(REPORT_HORIZONS)].dropna(how="all")
    return Result(factor, eligible, groups, report_ic, excess, returns, audit, holding_ic)
