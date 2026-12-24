"""逐日读取、验证、缓存。每个缓存只依赖当日分钟文件。"""
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd

from config import CACHE, MINUTES

GRID = np.r_[565, 570:690, 780:900]
FIELDS = ["ts", "symbol", "Close", "Volume", "Turnover"]
VERSION = "volume-support-v3"


def aggregate(table, day, ddof=1):
    """保留原始股票索引。时间网格或行情异常的股票整行置空。"""
    symbols = table["symbol"].combine_chunks().dictionary_encode()
    codes = pd.Index(symbols.dictionary.to_pylist())
    if symbols.null_count or not len(codes) or not codes.str.fullmatch(r"[0-9]{6}\.(SH|SZ|BJ)").all():
        raise ValueError(f"{day} 分钟股票代码异常")
    ids = symbols.indices.to_numpy()
    ts = table["ts"].to_numpy()
    times = (np.datetime64(day.date()) + GRID.astype("timedelta64[m]"))
    complete = np.bincount(ids) == len(GRID)
    # 正常文件按股连续，乱序或缺行时仅排序条数合格的股票。
    order = slice(None)
    if not (complete.all() and (ids[1:] >= ids[:-1]).all()
            and (ts.reshape(-1, len(GRID)) == times).all()):
        rows = np.flatnonzero(complete[ids])
        order = rows[np.lexsort((ts[rows], ids[rows]))]

    def matrix(field):
        return table[field].to_numpy()[order].reshape(-1, len(GRID))

    ok = (matrix("ts") == times).all(axis=1)
    close, volume, amount = (matrix(k) for k in FIELDS[2:])
    ok &= (np.isfinite(close) & (close > 0)).all(axis=1)
    for x in (volume, amount):
        ok &= (np.isfinite(x) & (x >= 0)).all(axis=1) & (x.sum(axis=1) > 0)
    close, volume = close[ok], volume[ok]
    # 相对首价求均值，避免均价附近的舍入误差改变成交量符号。
    change = close.astype(float, copy=False) - close[:, :1]
    diff = change.mean(axis=1, keepdims=True) - change
    low = volume.sum(axis=1, where=diff > 1e-10, dtype=float)
    high = volume.sum(axis=1, where=diff < -1e-10, dtype=float)
    stats = pd.DataFrame({"volume_std": volume.std(axis=1, ddof=ddof),
                          "volume_sum": volume.sum(axis=1),
                          "amount_sum": amount[ok].sum(axis=1),
                          "support_volume": low - high,
                          "effective_volume": low + high,
                          "minute_close": close[:, -1]}, index=codes[complete][ok])
    return stats.reindex(codes)


def daily_stats(path, day, cache, ddof=1):
    import pyarrow.parquet as pq

    if path.name != f"{day:%Y%m%d}.parquet":
        raise ValueError(f"分钟文件日期不符 {path}")
    info = path.stat()
    key = (VERSION, ddof, str(path.resolve()), info.st_size, info.st_mtime_ns)
    dest = cache / f"{path.stem}_{sha256(repr(key).encode()).hexdigest()[:20]}.parquet"
    if dest.exists():
        return pd.read_parquet(dest), True
    with pq.ParquetFile(path) as f:
        frame = aggregate(f.read(columns=FIELDS), day, ddof)
    cache.mkdir(parents=True, exist_ok=True)
    temp = dest.with_suffix(f".{uuid4().hex}.tmp")
    try:
        frame.to_parquet(temp)
        temp.replace(dest)
    finally:
        temp.unlink(missing_ok=True)
    return frame, False


def load_minutes(days, codes, source=MINUTES, cache=CACHE / "minutes"):
    paths = {pd.Timestamp(p.stem): p for p in Path(source).glob("????????.parquet")}
    if paths:
        print(f"分钟文件 {min(paths):%Y-%m-%d} 至 {max(paths):%Y-%m-%d}，共 {len(paths)} 日")
    frames, records = {}, []
    for day in days:
        if day not in paths:
            records.append((False, False, 0, 0))
            continue
        stats, hit = daily_stats(paths[day], day, cache)
        records.append((True, hit, len(stats), stats.volume_sum.isna().sum()))
        frames[day] = stats.reindex(codes)
    audit = pd.DataFrame(records, index=days, columns=["有分钟文件", "命中缓存", "文件股票", "异常股票"])
    print("分钟汇总", audit.sum().to_dict(), "缺文件日数", len(days) - len(frames))
    fields = {k: pd.DataFrame({d: f[k] for d, f in frames.items()}).T.reindex(index=days, columns=codes)
              for k in ("volume_std", "volume_sum", "amount_sum", "support_volume",
                        "effective_volume", "minute_close")}
    return fields, audit
