"""日线、成分及稀疏状态表，所有横截面按代码匹配。"""
from pathlib import Path

import numpy as np
import pandas as pd

from config import BASIC

FLAGS = {"limit": "return_limit_table", "st": "st_query",
         "halt": "suspension_table", "young": "sec_new_stock_table365"}

ADJUSTED = {"open": "S_DQ_ADJOPEN", "high": "S_DQ_ADJHIGH", "low": "S_DQ_ADJLOW",
            "close": "S_DQ_ADJCLOSE", "preclose": "S_DQ_ADJPRECLOSE",
            "adj_factor": "S_DQ_ADJFACTOR"}

# 只覆盖已核实的闭区间。断点当天两套价格已经一致。
PRICE_FIXES = {"000001.SZ": ("2010-01-04", "2025-05-27"),
               "000078.SZ": ("2010-01-04", "2023-07-11")}


def _fix_adjusted_prices(quotes, root):
    """按代码文件只提供复权字段，不扩展按日行情的覆盖范围。"""
    present = quotes["present"]
    for code, (start, end) in PRICE_FIXES.items():
        if code not in present:
            continue
        has_row = present.loc[start:end, code]
        days = has_row.index[has_row]
        if days.empty:
            continue
        path = Path(root) / "stock_adj_price/data_by_id" / f"{code}.pickle"
        src = pd.read_pickle(path)
        if (not isinstance(src.index, pd.DatetimeIndex) or not src.index.is_unique
                or src.index.hasnans or not src.columns.is_unique):
            raise ValueError(f"{path} 修正源日期或字段异常")
        part = src.reindex(days)
        valid = part["S_INFO_WINDCODE"].eq(code).fillna(False)
        values = part[list(ADJUSTED.values())]
        valid &= (np.isfinite(values) & values.gt(0)).fillna(False).all(axis=1)
        if not valid.all():
            raise ValueError(f"{code} {days[~valid][0]:%Y-%m-%d} 缺少有效的同代码复权行情")
        for key, field in ADJUSTED.items():
            # 不给按日文件中的缺价补值，也不跨日填充。
            original = quotes[key].loc[days, code]
            quotes[key].loc[days, code] = part[field].where(original.notna())
        print(f"内存修正复权行情 {code} {span(days)}")


def check_axes(base, *frames):
    if not base.index.is_unique or not base.columns.is_unique or not base.index.is_monotonic_increasing:
        raise ValueError("日期须唯一递增，代码须唯一")
    for frame in frames:
        if not (base.index.equals(frame.index) and base.columns.equals(frame.columns)):
            raise ValueError("日期或股票代码未对齐")


def span(days):
    return f"{days.min():%Y-%m-%d} 至 {days.max():%Y-%m-%d}（{len(days)} 日）" if len(days) else "无"


def calendar(root, start, end, warmup):
    paths = Path(root) / "stock_adj_price/data_by_date"
    dates = pd.DatetimeIndex(sorted(p.stem for p in paths.glob("????-??-??.pickle")))
    print("复权日线", span(dates))
    if not len(dates) or not dates.is_unique or type(warmup) is not int or warmup < 0:
        raise ValueError("请检查复权日线目录、交易日唯一性和非负整数预热期")
    i, j = dates.searchsorted(pd.Timestamp(start)), dates.searchsorted(pd.Timestamp(end), "right")
    if j <= i:
        raise ValueError("指定区间没有交易日")
    days = dates[max(0, i-warmup):j+21]
    # 原始行情存在而复权整日缺失时，不能跨过该日位移。
    raw = Path(root) / "stock_eod_price/data_by_date"
    extra = {p.stem for p in raw.glob("????-??-??.pickle")
             if f"{days[0]:%Y-%m-%d}" <= p.stem <= f"{days[-1]:%Y-%m-%d}"} - set(days.strftime("%Y-%m-%d"))
    if extra:
        raise ValueError(f"复权交易日历缺日，原始行情有 {sorted(extra)[:5]}")
    return days, dates[i:j]


def read_day(path, day):
    frame = pd.read_pickle(path)
    if (frame.empty or frame.index.name != "S_INFO_WINDCODE" or not frame.index.is_unique
            or frame.index.hasnans or not frame.index.str.fullmatch(r"[0-9]{6}\.(SH|SZ|BJ)", na=False).all()):
        raise ValueError(f"{path} 代码缺失、重复或格式错误")
    if not frame.TRADE_DT.astype(str).eq(f"{day:%Y-%m-%d}").fillna(False).all():
        raise ValueError(f"{path} 交易日与文件名不符")
    return frame


def daily(days, root=BASIC, raw=False, *, keep_zero_volume=False):
    fields = {**ADJUSTED, "volume": "S_DQ_VOLUME", "amount": "S_DQ_AMOUNT"}
    rows = {k: [] for k in [*fields, "present", "st", "halt"]}
    if raw:
        rows["raw_close"] = []
    for day in days:
        name = f"{day:%Y-%m-%d}.pickle"
        t = read_day(Path(root) / "stock_adj_price/data_by_date" / name, day)
        if (not t.is_ST.isin([True, False]).all() or
                not t.S_DQ_TRADESTATUS.map(lambda x: isinstance(x, str) and bool(x.strip())).all()):
            raise ValueError(f"{day} 日线状态异常")
        rows["present"].append(pd.Series(True, index=t.index))
        rows["st"].append(t.is_ST)
        rows["halt"].append(t.S_DQ_TRADESTATUS.str.contains("停牌"))
        for key, col in fields.items():
            rows[key].append(t[col])
        if raw:
            eod = read_day(Path(root) / "stock_eod_price/data_by_date" / name, day)
            rows["raw_close"].append(eod.S_DQ_CLOSE.reindex(t.index))
    result = {}
    for key, values in rows.items():
        frame = pd.concat(values, axis=1).T.set_axis(days)
        if key in ("st", "halt", "present"):
            result[key] = frame.eq(True)
        elif key == "volume" and keep_zero_volume:
            # 换手率保留明确记录的零成交，缺测仍为空。入池与结算另要求正成交。
            result[key] = frame.where(np.isfinite(frame) & frame.ge(0))
        else:
            result[key] = frame.where(np.isfinite(frame) & frame.gt(0))
    check_axes(result["open"], *result.values())
    _fix_adjusted_prices(result, root)
    return result


def table(root, name, days, members=False):
    frame = pd.read_pickle(Path(root) / "local_huge_table" / f"{name}.pickle")
    if members:
        frame = frame.T
    frame.index = pd.to_datetime(frame.index)
    if not frame.index.is_unique or not frame.columns.is_unique or frame.index.hasnans:
        raise ValueError(f"{name} 轴重复或日期无效")
    missing = days.difference(frame.index)
    print(name, span(frame.index))
    if len(missing):
        raise ValueError(f"{name} 缺少信号日 {missing[:5].strftime('%Y-%m-%d').tolist()}")
    return frame


def membership(hs, zz, present):
    records = []
    members = pd.DataFrame(False, index=present.index, columns=present.columns)
    for day in present.index:
        a, b = hs.loc[day].dropna(), zz.loc[day].dropna()
        union = set(a) | set(b)
        quotes = set(present.columns[present.loc[day]])
        matched = union & quotes
        members.loc[day, sorted(matched)] = True
        records.append((len(a), len(b), len(set(a) & set(b)), len(union),
                        ",".join(sorted(union - quotes)), len(matched)))
    audit = pd.DataFrame(records, index=present.index,
                         columns=["沪深300", "中证500", "交集", "并集", "无行情", "匹配"])
    return members, audit


def flags(frame, key, members):
    # 只对当日有行情的成分要求标签覆盖，已覆盖的空格表示未标记。
    missing = members.columns[members.any()].difference(frame.columns)
    if len(missing) or len(members.index.difference(frame.index)):
        raise ValueError(f"{key} 缺信号日或成分代码 {missing[:5].tolist()}")
    values = frame.reindex(index=members.index, columns=members.columns)
    allowed = [1, -1] if key == "limit" else [1]
    if (members & values.notna() & ~values.isin(allowed)).any().any():
        raise ValueError(f"{key} 含未知标记")
    return values


def screen(members, quotes, tags):
    check_axes(members, *quotes.values(), *tags.values())
    st, halt = tags["st"].eq(1), tags["halt"].eq(1)
    reasons = {"涨停": tags["limit"].eq(1), "跌停": tags["limit"].eq(-1),
               "ST": st | quotes["st"], "停牌": halt | quotes["halt"],
               "次新": tags["young"].eq(1), "无成交": ~quotes["volume"].gt(0),
               "收盘异常": ~quotes["close"].gt(0)}
    eligible = members.copy()
    audit = pd.DataFrame(index=members.index)
    for key, mask in reasons.items():
        audit[key] = (members & mask).sum(axis=1)
        eligible &= ~mask
    audit["ST冲突"] = (members & (st != quotes["st"])).sum(axis=1)
    audit["停牌冲突"] = (members & (halt != quotes["halt"])).sum(axis=1)
    audit["去重剔除"] = (members & ~eligible).sum(axis=1)
    audit["入池"] = eligible.sum(axis=1)
    return eligible, audit


def csi800_return(root, days):
    path = Path(root) / "index_eod_price/data_by_id/000906.SH.pickle"
    index = pd.read_pickle(path)
    index.index = pd.to_datetime(index.index)
    check_axes(index)
    if index.index.hasnans or len(days.difference(index.index)):
        raise ValueError("中证 800 指数行情缺少交易日或日期无效")
    quotes = index.loc[days, ["cp", "pcp"]].astype(float)
    quotes = quotes.where(np.isfinite(quotes) & quotes.gt(0))
    return quotes["cp"] / quotes["pcp"] - 1


def load_market(days, signals, root=BASIC, raw=False, *, extra=()):
    q = daily(days, root, raw or "raw_close" in extra, keep_zero_volume="float_mv" in extra)
    now = {k: v.loc[signals] for k, v in q.items()}
    hs, zz = (table(root, name + "成分总表", signals, True) for name in ("hs300", "zz500"))
    members, audit = membership(hs, zz, now["present"])
    tags = {}
    halt = q["halt"].copy()
    for key, name in FLAGS.items():
        frame = table(root, name, signals)
        tags[key] = flags(frame, key, members)
        if key == "halt":
            # 超出标签覆盖的结算日仍可按当日日线判定停牌。
            halt |= frame.reindex(index=days, columns=halt.columns).eq(1)
        del frame
    eligible, exclusions = screen(members, now, tags)
    tradable_open = q["open"].where(~halt & q["volume"].gt(0))
    history = {k: v.loc[:signals[-1]] for k, v in q.items() if k not in ("present", "st", "halt")}
    dates, codes = history["close"].axes
    for name in ("total_mv", "float_mv"):
        if name in extra:
            mv = table(root, name, dates).reindex(index=dates, columns=codes).astype(float)
            history[name] = mv.where(np.isfinite(mv) & mv.gt(0))
    if "csi800_return" in extra:
        history["csi800_return"] = csi800_return(root, dates)
    return history, eligible, tradable_open, audit.join(exclusions)
