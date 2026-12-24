"""全分钟净支撑量 F3、F6 共用行情和换手率分位，各做一次中性化。"""
from datetime import datetime

import numpy as np

from config import BASIC, INDUSTRY, MINUTES, RESULTS
from engine import prepare_data, report
from evaluation import evaluate
from factors.intraday import all_support, f3, f6, float_shares
from market import calendar, check_axes, load_market
from neutralization import load_industry, neutralize

TITLES = {"F3": "F3 全分钟净支撑量 · 衰减后中性化",
          "F6": "F6 全分钟净支撑量 · 中性化后调序"}


def support_inputs(data, eligible, industry):
    cap = data["total_mv"]
    raw = all_support(data)
    turnover = data["effective_volume"] / float_shares(data)
    check_axes(eligible, raw, turnover, cap, industry)
    valid = (eligible & np.isfinite(raw) & np.isfinite(turnover) & turnover.ge(0)
             & np.isfinite(cap) & cap.gt(0) & industry.notna())
    p = turnover.where(valid).rank(axis=1, method="average", pct=True)
    return raw.where(valid), p, cap, industry


def prepare_support(start, end, root=BASIC, source=MINUTES, industry_file=INDUSTRY):
    days, signals = calendar(root, start, end, 0)
    history, eligible, prices, audit = load_market(
        days, signals, root, extra=("float_mv", "total_mv"))
    # 只移除全期从未入池的列。逐日资格和等权基准保持原样。
    codes = eligible.columns[eligible.any()]
    eligible = eligible[codes]
    history = {k: history[k][codes] for k in ("close", "volume", "amount", "float_mv", "total_mv")}
    data, audit = prepare_data(history, eligible, audit, minute=True, source=source)
    industry = load_industry(industry_file, signals, codes)
    return support_inputs(data, eligible, industry), eligible, prices[codes], audit


def support_score(key, raw, p, cap, industry):
    if key not in TITLES:
        raise ValueError(f"未知净支撑量版本 {key}")
    signal = f3(raw, p) if key == "F3" else raw
    residual, _ = neutralize(signal, cap=cap, industry=industry)
    return f6(residual, p) if key == "F6" else residual


def run_support(key, prepared, *, details=False, plot=True):
    inputs, eligible, prices, audit = prepared
    score = support_score(key, *inputs)
    result = evaluate(score, eligible, prices)
    result.audit = audit.join(result.audit)
    folder = RESULTS / key.lower() / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    report(result, TITLES[key], folder, plot, details)
    return result
