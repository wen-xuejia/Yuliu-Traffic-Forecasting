"""Generate the report figures and case-study data from the shipped experiment outputs."""
import csv
import json
from datetime import datetime, timedelta

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

from traffic.data import DAY, ROOT, STATIONS, TRAIN_END, TrafficData


RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
TEAL, BLUE, AMBER, INK = "#007d78", "#3768ac", "#bd6926", "#283746"
LABELS = {"persistence": "持续性", "daily": "前日同期", "ridge": "岭回归",
          "gru_plain": "GRU 无日历", "gru_time": "GRU 日历",
          "lstm_time": "LSTM 日历", "gru_robust": "GRU 缺测增强"}


def setup():
    available = {f.name for f in font_manager.fontManager.ttflist}
    for font in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei", "Arial Unicode MS"):
        if font in available:
            plt.rcParams["font.family"] = font
            break
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#9ba8af", "axes.labelcolor": INK, "text.color": INK,
                         "xtick.color": INK, "ytick.color": INK, "axes.unicode_minus": False,
                         "figure.dpi": 160, "savefig.dpi": 180})
    FIGURES.mkdir(parents=True, exist_ok=True)


def rows(name):
    with (RESULTS / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def conclude(fig, name):
    fig.tight_layout(pad=0.8)
    fig.savefig(FIGURES / name, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def profile(data):
    days = data.flow[:TRAIN_END].reshape(-1, DAY, len(STATIONS))
    weekdays = (np.arange(len(days)) + 4) % 7 < 5
    fig, ax = plt.subplots(figsize=(8, 2.55))
    by_group = {}
    for tag, name, select, color in [("weekday", "周一至周五", weekdays, TEAL),
                                     ("weekend", "周六与周日", ~weekdays, AMBER)]:
        curve = days[select].mean(axis=(0, 2))
        ax.plot(np.arange(DAY) / 12, curve, label=name, color=color, lw=2)
        by_group[tag] = {"days": int(select.sum()), "peak_slot": int(curve.argmax()),
                         "peak_mean": float(curve.max())}
    ax.set(xlim=(0, 24), ylim=(0, None), xticks=np.arange(0, 25, 3),
           xlabel="当地时刻（小时）", ylabel="平均车流量（辆 / 5 分钟）")
    ax.grid(axis="y", alpha=.17)
    ax.legend(frameon=False, ncol=2, loc="lower right")
    conclude(fig, "01_训练期日内车流.png")
    return by_group


def horizon_plot():
    metrics = rows("metrics.csv")
    fig, axes = plt.subplots(1, 2, figsize=(8, 2.8), sharey=True)
    for ax, scenario, title in zip(axes, ("clean", "gap15"), ("完整输入", "末端连续缺测 15 分钟")):
        for method, color, mark in [("persistence", "#83919f", "s"), ("ridge", BLUE, "^"),
                                    ("gru_time", AMBER, "D"), ("gru_robust", TEAL, "o")]:
            if method == "ridge":
                gap = "0" if scenario == "clean" else "3"
                records = [r for r in rows("ridge_metrics.csv") if r["missing_steps"] == gap
                           and r["horizon_minutes"] != "0"]
            else:
                records = [r for r in metrics if r["model"] == method and
                           r["scenario"] == scenario and r["horizon_min"] != "0"]
            ax.plot([5, 10, 15], [float(r["mae"]) for r in records], marker=mark, color=color,
                    markersize=4, label=LABELS[method], lw=1.65)
        ax.set(xticks=[5, 10, 15], xticklabels=["+5", "+10", "+15"], xlabel="预测步长（分钟）", title=title)
        ax.grid(axis="y", alpha=.2)
    axes[0].set_ylabel("MAE（辆 / 5 分钟）")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.5, 1.10), ncol=4, frameon=False)
    conclude(fig, "02_分步长测试误差.png")


def cases(data, archive):
    origin = archive["origin"]
    truth, predicted = archive["truth"], archive["gru_robust_clean"]
    # Deterministically choose the closest windows to the 50th and 99th percentiles.
    absolute = np.abs(predicted - truth).mean(axis=2)
    fig, axes = plt.subplots(1, 2, figsize=(8, 2.8))
    examples = []
    for ax, quantile, title in zip(axes, (.50, .99), ("中位误差窗口", "高误差窗口（第 99 百分位）")):
        row, col = np.unravel_index(np.abs(absolute - np.quantile(absolute, quantile)).argmin(), absolute.shape)
        t = int(origin[row])
        date = datetime(2016, 7, 1) + timedelta(minutes=t*5)
        observed = data.flow[t-11:t+1, col]
        future = truth[row, col]
        predicted_future = predicted[row, col]
        ax.axvspan(0, 15, color="#e6f3f2")
        ax.plot(np.arange(-55, 1, 5), observed, lw=1.75, color=INK, label="输入观测")
        ax.plot([0, 5, 10, 15], [observed[-1], *future], "--o", color=BLUE, ms=3, label="真实未来")
        ax.plot([0, 5, 10, 15], [observed[-1], *predicted_future], "-o", color=TEAL, ms=3, label="模型预测")
        ax.set(xticks=[-55, -30, 0, 15], xlabel="距预测起点（分钟）", title=title)
        ax.grid(axis="y", alpha=.18)
        examples.append(dict(index=int(STATIONS[col]), origin=t, date=date.strftime("%Y-%m-%d %H:%M"),
                             actual=future.tolist(), predicted=predicted_future.tolist(),
                             latest=float(observed[-1]), mae=float(absolute[row, col])))
    axes[0].set_ylabel("车流量（辆 / 5 分钟）")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.5, 1.10), ncol=3, frameon=False)
    conclude(fig, "03_代表性预测窗口.png")
    return examples


def audit_days(archive):
    """Paired descriptive results by first target day, keeping overlapping windows together."""
    days = (archive["origin"] + 1) // DAY
    abs_plain = np.abs(archive["gru_time_gap15"] - archive["truth"])
    abs_aug = np.abs(archive["gru_robust_gap15"] - archive["truth"])
    daily = []
    for day in np.unique(days):
        keep = days == day
        raw, aug = (float(x[keep].mean(dtype=np.float64)) for x in (abs_plain, abs_aug))
        date = datetime(2016, 7, 1) + timedelta(days=int(day))
        daily.append(dict(date=date.strftime("%Y-%m-%d"), gru_time_mae=raw,
                          gru_robust_mae=aug, improvement=raw-aug))
    with (RESULTS / "daily_gap_comparison.csv").open("w", encoding="utf-8-sig", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(daily[0]))
        out.writeheader()
        out.writerows(daily)
    return sum(r["improvement"] > 0 for r in daily)


def main():
    setup()
    data = TrafficData(ROOT / "data/pems08.npz")
    design = profile(data)
    horizon_plot()
    with np.load(RESULTS / "test_predictions.npz", allow_pickle=False) as archive:
        examples = cases(data, archive)
        improved_days = audit_days(archive)
    summary = dict(profile=design, cases=examples, gap_improved_days=improved_days,
                   observed_zero_cells=int(np.sum(data.flow == 0)), selected_cells=int(data.flow.size))
    (RESULTS / "analysis_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Figures and case studies:", FIGURES)


if __name__ == "__main__":
    main()
