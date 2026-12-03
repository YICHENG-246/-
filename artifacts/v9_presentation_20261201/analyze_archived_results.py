"""Quantify uncertainty and classification errors in the archived evaluations."""

from collections import defaultdict
from pathlib import Path

import matplotlib
import numpy as np

from build_evidence import DATASETS, FINAL, METRICS, OUT, read_json, read_rows, write_rows


matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt


BOOTSTRAPS = 10_000
SEED = 20261201
DISPLAY = {"accuracy": "准确率", "sensitivity": "敏感度", "specificity": "特异度",
           "mcc": "MCC", "auc": "AUC"}


def calculate_metrics(pos, neg, above_threshold):
    """Compute the five metrics from score-bin counts by class."""
    tp, fp = int(pos[above_threshold].sum()), int(neg[above_threshold].sum())
    fn, tn = int(pos.sum()) - tp, int(neg.sum()) - fp
    concordance = pos @ (np.cumsum(neg) - neg / 2)
    mcc_denominator = np.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
    return np.array([
        (tp + tn) / (tp + fp + fn + tn),
        tp / (tp + fn),
        tn / (tn + fp),
        (tp * tn - fp * fn) / mcc_denominator if mcc_denominator else 0,
        concordance / ((tp + fn) * (fp + tn)),
    ])


def summarize_test(dataset, rng):
    result = read_json(FINAL / dataset / "test_result.json")
    predictions = read_rows(FINAL / dataset / "test_predictions.csv")
    scores = np.array([float(row["probability"]) for row in predictions])
    labels = np.array([int(row["label"]) for row in predictions])
    assert np.isin(labels, [0, 1]).all() and np.isfinite(scores).all()
    assert np.all((scores >= 0) & (scores <= 1))
    unique_scores, indices = np.unique(scores, return_inverse=True)
    counts = [np.bincount(indices[labels == cls], minlength=unique_scores.size) for cls in (1, 0)]
    above_threshold = unique_scores >= result["threshold"]
    point = calculate_metrics(*counts, above_threshold)
    for metric, value in zip(METRICS, point, strict=True):
        assert np.isclose(value, result["metrics"][metric], rtol=1e-12, atol=1e-12)

    samples = [rng.multinomial(int(count.sum()), count / count.sum(), size=BOOTSTRAPS)
               for count in counts]
    draws = np.array([calculate_metrics(pos, neg, above_threshold)
                      for pos, neg in zip(*samples, strict=True)])
    lower, upper = np.percentile(draws, (2.5, 97.5), axis=0)
    rows = [{"dataset": dataset, "model": result["model_id"], "n_test": len(predictions),
             "metric": metric, "estimate": estimate, "lower_95": lo, "upper_95": hi,
             "bootstrap_draws": BOOTSTRAPS, "rng_seed": SEED}
            for metric, estimate, lo, hi in zip(METRICS, point, lower, upper, strict=True)]
    return rows, result["metrics"]


def format_score(metric, value):
    return f"{value:.3f}" if metric == "mcc" else f"{value:.2%}"


def build_report(intervals, confusion, baselines):
    lines = [
        "NeuroHiera V9 实验结果与核验记录", "",
        "1. 对比实验", "",
        "各行的 V9 指标由现有预测概率、标签和该轮已锁定阈值复算。",
        "每个数据集按标签分层进行 10,000 次有放回重抽样。固定原阈值，取 2.5% 和 97.5% 分位点。",
        "区间只量化已锁定模型在该测试集上的样本不确定性。它未纳入重训波动或序列家族内相关性。",
        "BiToxNet 一列为原文 Table 1 报告值，点估计对照不支持配对显著性检验。",
        "项目此前使用过同一测试集，因此这里是回顾性对照。", "",
    ]
    for dataset in DATASETS:
        rows = [row for row in intervals if row["dataset"] == dataset]
        lines.append(f"{dataset}   {rows[0]['model']}   n={rows[0]['n_test']}")
        for row in rows:
            metric = row["metric"]
            values = [format_score(metric, row[key]) for key in ("estimate", "lower_95", "upper_95")]
            baseline = format_score(metric, baselines[dataset][metric])
            lines.append(f"  {DISPLAY[metric]}  {values[0]} [{values[1]}, {values[2]}]   BiToxNet {baseline}")
        lines.append("")

    lines.extend(["2. 分类头消融", "", "配对差值为减层变体减去原 V9_Anchor。每折两组结果共用外层验证划分，MCC 的计算阈值均为 0.5。"])
    folds = defaultdict(list)
    for row in read_rows(OUT / "paired_ablation_folds.csv"):
        folds[row["dataset"]].append(row)
    for dataset in DATASETS:
        rows = folds[dataset]
        if len(rows) != 5:
            lines.append(f"  {dataset}  {len(rows)}/5 折有配对记录，五折汇总缺失。")
            continue
        lines.append(f"  {dataset}  5/5 折")
        for metric in ("auc", "mcc"):
            delta = [float(row[f"anchor1h_{metric}"]) - float(row[f"anchor_{metric}"]) for row in rows]
            lines.append(f"    Δ{metric.upper()}  均值 {np.mean(delta):+.4f}，折间范围 [{min(delta):+.4f}, {max(delta):+.4f}]")
    lines.extend([
        "不同外层折的训练样本有重叠。上述范围只用于描述折间波动。",
        "Peptide 的分类头对照基于 V9_Anchor，Peptide 独立测试主结果来自 V9_Std。",
        "本次可核验结果只覆盖一项分类头消融。", "",
        "3. 模型误差诊断", "",
        "固定该轮阈值后的漏报率以真实阳性为分母，误报率以真实阴性为分母。",
    ])
    for dataset, metrics in confusion.items():
        fn, fp = metrics["fn"], metrics["fp"]
        n_pos, n_neg = metrics["n_pos"], metrics["n_neg"]
        lines.append(f"  {dataset}  漏报 {fn}/{n_pos} ({fn/n_pos:.2%})，误报 {fp}/{n_neg} ({fp/n_neg:.2%})")
    audit = read_rows(OUT / "split_similarity_audit.csv")
    peptide = next(row for row in audit if row["dataset"] == "Peptide" and row["threshold"] == "at_least_90pct")
    lines.extend([
        f"既有同源性审计中，Peptide 有 {peptide['matches']}/{peptide['test_n']} 条测试样本与训练样本命中至少 90% 序列一致性。",
        "这两项诊断分别描述分类错误和数据划分。当前结果无法将错误归因到相似性或具体序列特征。", "",
        "复算输入和校验和见 evidence_verification.json。完整论文方法对照见 independent_test_comparison.csv。",
        "论文来源 https://pmc.ncbi.nlm.nih.gov/articles/PMC13040786/#Tab1",
    ])
    (OUT / "experiment_results.txt").write_text("\n".join(lines) + "\n", encoding="utf-8-sig")


def plot_intervals(intervals, baselines):
    cjk_font = Path("C:/Windows/Fonts/msyh.ttc")
    if cjk_font.is_file():
        font_manager.fontManager.addfont(cjk_font)
        plt.rcParams["font.family"] = "Microsoft YaHei"
    fig, axes = plt.subplots(2, 3, figsize=(11.7, 6.9), layout="constrained")
    for ax, metric in zip(axes.flat[:len(METRICS)], METRICS, strict=True):
        rows = [row for row in intervals if row["metric"] == metric]
        values = np.array([row["estimate"] for row in rows])
        lo = np.array([row["lower_95"] for row in rows])
        hi = np.array([row["upper_95"] for row in rows])
        y = np.arange(len(DATASETS))
        ax.errorbar(values, y, xerr=[values - lo, hi - values], fmt="o", capsize=4,
                    color="#006E68", label="NeuroHiera V9 / 95% CI")
        ax.scatter([baselines[dataset][metric] for dataset in DATASETS], y, marker="D", s=27,
                   color="#627990", label="BiToxNet Table 1")
        ax.set(title=DISPLAY[metric], yticks=y, yticklabels=DATASETS, ylim=(2.55, -0.55))
        ax.set_xlim((0.60, 1.0) if metric == "mcc" else (0.78, 1.01))
        if metric != "mcc":
            ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(xmax=1, decimals=0))
        ax.grid(axis="x", color="#D8E4E9")
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
    axes.flat[-1].axis("off")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    axes.flat[-1].legend(handles, labels, loc="upper left", bbox_to_anchor=(0, 0.72), frameon=False)
    axes.flat[-1].text(0.02, 0.38, "区间仅反映 V9 在本测试集上的抽样波动。\n论文值为点估计，差异仅作描述。",
                      va="top", color="#4D6273", fontsize=10)
    fig.suptitle("独立测试五项指标与 95% Bootstrap 区间", fontsize=19, fontweight="bold")
    fig.savefig(OUT / "metrics_with_intervals.png", dpi=190, facecolor="white")
    plt.close(fig)


def main():
    rng = np.random.default_rng(SEED)
    intervals, confusion = [], {}
    for dataset in DATASETS:
        results, confusion[dataset] = summarize_test(dataset, rng)
        intervals.extend(results)
    baselines = {row["dataset"]: {metric: float(row[metric]) for metric in METRICS}
                 for row in read_rows(OUT / "independent_test_comparison.csv") if row["method"] == "BiToxNet"}
    write_rows("bootstrap_metrics.csv", intervals)
    build_report(intervals, confusion, baselines)
    plot_intervals(intervals, baselines)


if __name__ == "__main__":
    main()
