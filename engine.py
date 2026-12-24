"""共享回测流程，负责对齐数据、评价因子和输出报告。"""
from datetime import datetime

from config import BASIC, INDUSTRY, MINUTES, RESULTS
from neutralization import adjust_factor
from evaluation import evaluate
from market import calendar, check_axes, load_market, span


def prepare_data(history, eligible, audit, minute=False, source=MINUTES):
    data = history.copy()
    days, codes = data["close"].axes
    if minute:
        from minute import load_minutes
        stats, quality = load_minutes(days, codes, source)
        data.update(stats)
        for key, field, scale, tol in [("股数", "volume", 100, .5), ("金额", "amount", 1000, 1.)]:
            observed, expected = data[field+"_sum"], data[field] * scale
            paired = observed.notna() & expected.notna()
            quality[key+"不符"] = (paired & observed.sub(expected).abs().gt(tol)).sum(axis=1)
        quality["入池缺分钟"] = (eligible & stats["volume_sum"].loc[eligible.index].isna()).sum(axis=1)
        audit = audit.join(quality)
    # 指数是所有股票共用的一条日收益率序列，只校验日期轴。
    if "csi800_return" in data and not days.equals(data["csi800_return"].index):
        raise ValueError("中证 800 指数日期未对齐")
    check_axes(data["close"], *(v for k, v in data.items() if k != "csi800_return"))
    return data, audit


def calculate(func, history, eligible, prices, audit, minute=False, source=MINUTES,
              *, neutralize=False, root=BASIC, industry_file=INDUSTRY):
    data, audit = prepare_data(history, eligible, audit, minute, source)
    factor = func(data)
    check_axes(data["close"], factor)
    score = factor.loc[eligible.index]
    if not isinstance(neutralize, bool):
        raise TypeError("neutralize 请传入 True 或 False")
    if neutralize:
        score, diagnostics = adjust_factor(score, eligible, root, industry_file)
        audit = audit.join(diagnostics)
    result = evaluate(score, eligible, prices)
    result.audit = audit.join(result.audit)
    return result


def report(result, name, directory, plot=True, details=False):
    a = result.audit
    print(f"\n{name} | 信号日 {span(a.index)}")
    print(a.drop(columns="基准").select_dtypes("number").agg(["min", "max", "sum"]).T.to_string())
    print("首末日入池", a.入池.iloc[[0, -1]].tolist(), "无行情代码组合及天数", a.无行情.value_counts().to_dict())
    print("因子有效日", span(a.index[a.有效因子 > 0]))
    for n, col in result.ic.items():
        print(f"{n} 日 Rank IC 均值 {col.mean():.8f}，有效信号 {span(col.dropna().index)}")
    print("分组卖出日", span(result.excess.index))
    if details:
        directory.mkdir(parents=True, exist_ok=True)
        for key in ("audit", "factor", "eligible", "groups", "ic", "excess"):
            getattr(result, key).to_csv(directory / f"{key}.csv", encoding="utf-8-sig")
    if plot:
        from charts import draw
        draw(result, name, directory)
        print("图表", directory)


def run(func, start, end, *, name=None, warmup=0, minute=False, raw=False,
        root=BASIC, source=MINUTES, plot=True, details=False, extra=(),
        neutralize=False, industry_file=INDUSTRY):
    if not isinstance(neutralize, bool):
        raise TypeError("neutralize 请传入 True 或 False")
    days, signals = calendar(root, start, end, warmup)
    market = load_market(days, signals, root, raw, extra=extra)
    return run_prepared(func, market, name=name, minute=minute, root=root, source=source,
                        plot=plot, details=details, neutralize=neutralize, industry_file=industry_file)


def run_prepared(func, market, *, name=None, minute=False, root=BASIC, source=MINUTES,
                 plot=True, details=False, neutralize=False, industry_file=INDUSTRY):
    """复用同一批行情和筛选结果，逐个因子评价并独立保存。"""
    result = calculate(func, *market, minute=minute, source=source,
                       neutralize=neutralize, root=root, industry_file=industry_file)
    title = name or func.__name__
    if neutralize:
        title += " · 市值与行业中性"
    folder = RESULTS / func.__name__ / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    report(result, title, folder, plot, details)
    return result
