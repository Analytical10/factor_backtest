"""日频量价基准。按完整交易日历计算，股票池由评价层筛选。"""
import numpy as np


def size(data):
    mv = data["total_mv"]
    return np.log(mv.where(mv > 0))


def rev20(data):
    close = data["close"]
    return 1 - close / close.shift(20)


def mom250(data):
    close = data["close"]
    return close.shift(20) / close.shift(250) - 1


def vol20(data):
    returns = data["close"].pct_change(fill_method=None)
    return returns.rolling(20).std(ddof=1)


def turn20(data):
    # 成交量为手，流通市值为万元，流通股本用当日未复权价格反推。
    cap, price = data["float_mv"], data["raw_close"]
    shares = cap.where(cap > 0) * 10000 / price.where(price > 0)
    turnover = data["volume"] * 100 / shares
    return turnover.rolling(20).mean()


def beta60(data):
    returns = data["close"].pct_change(fill_method=None)
    market = data["csi800_return"]
    variance = market.rolling(60).var()
    covariance = returns.rolling(60).cov(market)
    return covariance.div(variance.where(variance > 0), axis=0)
