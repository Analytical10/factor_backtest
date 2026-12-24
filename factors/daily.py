"""基于日线行情的因子。"""


def close_return(data):
    """复权收盘价一日收益，需预热 1 个交易日。"""
    close = data["close"]
    return close / close.shift(1) - 1
