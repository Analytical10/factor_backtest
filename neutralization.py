"""按信号日、在有效股票池内对因子做等权截面回归。"""
from pathlib import Path

import numpy as np
import pandas as pd

from market import check_axes, table


def load_industry(path, days, codes):
    """按日期和代码匹配当日中信一级行业，不跨日填补。"""
    import h5py

    industry = pd.DataFrame(np.nan, index=days, columns=codes)
    with h5py.File(Path(path), "r") as f:
        months = days.strftime("%Y%m")
        for month in months.unique():
            group = f[f"s_{month}"]
            part = pd.DataFrame(group["block0_values"][:],
                                index=pd.to_datetime(group["axis1"][:], unit="ns"),
                                columns=group["block0_items"].asstr()[:])
            check_axes(part)
            selected = days[months == month]
            industry.loc[selected] = part.loc[selected].reindex(columns=codes).to_numpy()
    return industry.where(np.isfinite(industry) & industry.gt(0))


def adjust_factor(factor, eligible, root, industry_file):
    """在信号日入池股票上联合回归，返回原始日期和股票轴上的残差。"""
    check_axes(factor, eligible)
    days = eligible.index
    codes = eligible.columns[eligible.any()]
    score = factor[codes].where(eligible[codes])
    cap = table(root, "total_mv", days).reindex(index=days, columns=codes).astype(float)
    industry = load_industry(industry_file, days, codes)
    residual, audit = neutralize(score, cap=cap, industry=industry)
    return residual.reindex(columns=factor.columns), audit


def neutralize(score, *, cap, industry):
    """逐日等权回归，解释变量为行业虚拟变量和对数总市值。"""
    check_axes(score, cap, industry)
    valid = np.isfinite(score) & np.isfinite(cap) & cap.gt(0) & industry.notna()
    result = np.full(score.shape, np.nan)
    records = []
    for i, mask in enumerate(valid.to_numpy(dtype=bool, na_value=False)):
        y = score.iloc[i].to_numpy(dtype=float)[mask]
        groups = pd.factorize(industry.iloc[i].to_numpy()[mask])[0]
        counts = np.bincount(groups)

        def means(values):
            return np.bincount(groups, weights=values) / counts

        # 行业内同时去除因子与规模均值，再拟合全截面共用的规模系数。
        residual = y - means(y)[groups]
        size = np.log(cap.iloc[i].to_numpy(dtype=float)[mask])
        x = size - means(size)[groups]
        xx = x @ x
        rank = len(counts)
        if xx > 1e-24:
            rank += 1
            residual -= x * ((x @ residual) / xx)
        if len(y) <= rank or np.linalg.norm(residual) <= 1e-12 * np.linalg.norm(y):
            records.append((len(y), len(counts), np.nan, np.nan))
            continue
        corr = np.nan
        centered = size - size.mean()
        if np.linalg.norm(centered) > 1e-12:
            corr = abs(centered @ residual) / (np.linalg.norm(centered) * np.linalg.norm(residual))
        result[i, mask] = residual
        records.append((len(y), len(counts), np.max(np.abs(means(residual))), corr))
    audit = pd.DataFrame(records, index=score.index,
                         columns=["n_fit", "n_groups", "max_abs_group_mean", "abs_log_cap_corr"])
    return pd.DataFrame(result, index=score.index, columns=score.columns), audit
