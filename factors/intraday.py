"""基于分钟汇总数据的日频因子。"""


def minute_dispersion(data):
    """当日分钟成交量样本标准差除以总量，无需预热。"""
    total = data["volume_sum"]
    return data["volume_std"] / total.where(total.gt(0))
