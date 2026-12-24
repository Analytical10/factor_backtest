"""基于分钟汇总数据的日频因子。"""
import numpy as np


def minute_dispersion(data):
    """当日分钟成交量样本标准差除以总量，无需预热。"""
    total = data["volume_sum"]
    return data["volume_std"] / total.where(total.gt(0))


def float_shares(data):
    cap, price = data["float_mv"], data["minute_close"]
    return cap.where(cap > 0) * 10000 / price.where(price > 0)


def all_support(data):
    """全分钟净支撑股数 / 流通股本，含集合竞价，不做滚动平滑。"""
    return data["support_volume"] / float_shares(data)


def f3(raw, p):
    """中性化前仅衰减高换手的正支撑量，最高分位权重精确为零。"""
    u = ((p - .8) / .2).clip(0, 1)
    weight = np.cos(np.pi / 2 * u).mask(p.eq(1), 0.)
    return raw.mask(raw.gt(0) & p.gt(.8), raw * weight).where(p.notna())


def f6(residual, p):
    """中性化后，仅压低高换手且残差分位超过 60% 的股票得分。"""
    rank = residual.where(p.notna()).rank(axis=1, method="average", pct=True)
    penalty = .5 * (rank - .6).clip(lower=0)
    return rank - penalty.where(p.gt(.8), 0.)
