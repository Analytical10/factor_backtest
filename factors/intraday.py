"""基于分钟汇总数据的日频因子。"""


def minute_dispersion(data):
    """当日分钟成交量样本标准差除以总量，无需预热。"""
    total = data["volume_sum"]
    return data["volume_std"] / total.where(total.gt(0))


def all_support(data):
    """全分钟净支撑股数 / 流通股本，含集合竞价，不做滚动平滑。"""
    cap, price = data["float_mv"], data["minute_close"]
    shares = cap.where(cap > 0) * 10000 / price.where(price > 0)
    return data["support_volume"] / shares
