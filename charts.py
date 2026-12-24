"""生成三张中文 PNG。"""
import os
import sys
from pathlib import Path

from config import CACHE

# 直接用 Miniforge 的 python.exe 运行时也能找到绘图用的本地动态库。
bin_dir = Path(sys.prefix) / "Library/bin"
if os.name == "nt" and bin_dir.is_dir():
    os.environ["PATH"] = str(bin_dir) + os.pathsep + os.environ.get("PATH", "")
os.environ.setdefault("MPLCONFIGDIR", str(CACHE / "mpl"))
import matplotlib

matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.ticker import PercentFormatter

IC_COLORS = ["#007E83", "#D05C27", "#4F58B1"]
GROUP_COLORS = ["#103D81", "#2478BC", "#00A4BB", "#007963", "#72A742",
                "#D3A125", "#EE7826", "#D33146", "#AF549A", "#54297A"]


def draw(result, name, folder):
    ic, excess = result.ic, result.excess
    if ic.empty or excess.empty:
        raise ValueError("没有可评价的 IC 或分组收益，请检查分钟覆盖、因子离散度、入池人数和后续开盘价")
    available = {f.name for f in font_manager.fontManager.ttflist}
    fonts = ["Microsoft YaHei", "Noto Sans CJK SC", "SimHei", "SimSun"]
    font = next((f for f in fonts if f in available), None)
    if not font:
        raise RuntimeError("未找到中文字体，请安装微软雅黑或 Noto Sans CJK SC")
    folder.mkdir(parents=True, exist_ok=True)

    def chart(title, axis, frame, note):
        fig, ax = plt.subplots(figsize=(11, 5.9))
        fig.subplots_adjust(left=.095, right=.95, bottom=.135, top=.735)
        fig.text(.064, .885, title, fontsize=20, weight="bold", color="#143554")
        fig.text(.945, .892, name, fontsize=14, color="#146766", ha="right")
        interval = f"{frame.index[0]:%Y.%m.%d} 至 {frame.index[-1]:%Y.%m.%d}"
        fig.text(.066, .822, f"{axis}  {interval}    |    {note}", fontsize=11, color="#495F73")
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=9, colors="#425972")
        ax.grid(axis="y", lw=.75, color="#DBE5EE")
        ax.axhline(0, color="#8298AB", lw=1)
        return fig, ax

    def lines(ax, frame, palette, labels):
        for col, color, label in zip(frame, palette, labels):
            ax.plot(range(len(frame)), frame[col].cumsum(), color=color, label=label,
                    lw=2 if len(labels) == 3 else 1.45, marker="." if len(frame) < 3 else None)
        ax.legend(loc="lower left", bbox_to_anchor=(0, 1.015), ncol=len(labels), frameon=False,
                  handlelength=1.7, columnspacing=1.4, handletextpad=.5, borderaxespad=0)
        ax.margins(x=.012, y=.09)
        # 等距展示有效交易日，保留真实首末日期，避免把刻度标在休市日。
        ticks = sorted({round(i * (len(frame) - 1) / 6) for i in range(7)})
        ax.set_xticks(ticks, frame.index[ticks].strftime("%Y-%m-%d"))

    def save(fig, filename):
        fig.savefig(folder / filename, dpi=150, facecolor="white")
        plt.close(fig)

    with plt.rc_context({"font.family": font, "axes.unicode_minus": False, "font.size": 10}):
        labels = [f"{n} 日" for n in ic]
        fig, ax = chart("累计 Rank IC", "信号日", ic, "中证 800 筛选池    |    每日秩相关系数算术累加（无量纲）")
        lines(ax, ic, IC_COLORS, labels)
        save(fig, "cumulative_rank_ic.png")

        fig, ax = chart("十组累计超额收益", "卖出日", excess,
                        "1 日持有，逐日累加    |    相对筛选池等权    |    Q1 最低，Q10 最高")
        lines(ax, excess, GROUP_COLORS, list(excess))
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=1))
        save(fig, "cumulative_excess.png")

        curve = result.holding_ic
        means, counts = curve.mean(), curve.count()
        fig, ax = chart("持有周期与平均 Rank IC", "信号日", curve,
                        "中证 800 筛选池    |    T+1 开盘买入，持有 h 个交易日后开盘卖出")
        fig.subplots_adjust(bottom=.23, top=.77, right=.975)
        ax.set_ylabel("平均 Rank IC", color="#425972")
        ax.set_xticks(means.index)
        ax.set_xlim(.5, len(means) + .5)
        ax.plot(means.index, means, color=IC_COLORS[0], lw=2.2, marker="o",
                markersize=6, markeredgecolor="white")
        ax.margins(y=.15)
        # 与刻度对齐，保留每个期限的均值和有效天数。无样本时曲线断开。
        for y, label, values in [
            (-.19, "均值", [f"{v:.4f}" if c else "—" for v, c in zip(means, counts)]),
            (-.30, "有效天数", counts),
        ]:
            ax.text(-.01, y, label, transform=ax.transAxes, ha="right", va="center",
                    fontsize=9, color="#425972")
            for h, value in zip(means.index, values):
                ax.text(h, y, value, transform=ax.get_xaxis_transform(), ha="center",
                        va="center", fontsize=8, color="#143554")
        ax.text(-.01, -.062, "持有天数", transform=ax.transAxes, ha="right", va="center",
                fontsize=9, color="#425972")
        save(fig, "mean_rank_ic.png")
