"""Replay formal V4 CV and produce comparisons without opening test data."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.full_engine import verify_full_run, METRIC_KEYS, source_hashes
from src.data import load_split, load_folds
from src.metrics import binary_metrics
from src.utils import PROJECT_ROOT, read_json, write_json, timestamp, sha256_file, write_frozen, json_bytes

MODELS = ("B0_residue_mean_mlp", "V1_local", "V4_full")
DATASETS = ("Protein", "Peptide", "Combined")


def checked_predictions(folder, dataset, summary):
    frame = load_split(dataset)
    folds = load_folds(dataset, frame)
    predictions = pd.read_csv(folder / "oof_predictions.csv")
    if not np.array_equal(predictions.row_index, np.arange(len(frame))):
        raise ValueError(f"OOF row coverage differs: {folder}")
    if predictions.seq_sha256.tolist() != folds.sequence_sha256.tolist() or predictions.label.tolist() != frame.Label.tolist() or predictions.fold.tolist() != folds.fold.tolist():
        raise ValueError(f"OOF alignment differs: {folder}")
    metrics = binary_metrics(predictions.label.to_numpy(), predictions.probability.to_numpy(), 0.5)
    for key in METRIC_KEYS:
        if abs(metrics[key] - summary["oof_metrics"][key]) > 1e-12:
            raise ValueError(f"Saved metric does not match prediction file: {folder}/{key}")
    return predictions


def main():
    report = {"created_at": timestamp(), "status": "passed", "evaluation": "training_CV_not_independent_test",
              "independent_test_evaluated": False, "datasets": {}, "source_hashes": source_hashes(),
              "plan_sha256": sha256_file(PROJECT_ROOT / "configs" / "full_cv_plan.json")}
    report["source_hashes"]["scripts/analyze_full_cv.py"] = sha256_file(__file__)
    report["source_hashes"]["configs/full_cv_plan.json"] = report["plan_sha256"]
    stage3 = read_json(PROJECT_ROOT / "artifacts" / "stage3_verification.json")
    stage4 = read_json(PROJECT_ROOT / "artifacts" / "stage4_verification.json")
    comparisons, transitions, probability_diagnostics = [], [], []
    fig, axes = plt.subplots(3, 2, figsize=(12, 10), constrained_layout=True)
    for row, dataset in enumerate(DATASETS):
        folder = PROJECT_ROOT / "runs" / f"{dataset}_V4_full_seed42"
        verification = verify_full_run(folder)
        summary = read_json(folder / "summary.json")
        if summary["is_development_run"] or summary["folds_executed"] != [1, 2, 3, 4, 5]:
            raise ValueError("Formal complete five-fold V4 run required")
        predictions_by_model, summaries = {}, {}
        for model in MODELS:
            location = PROJECT_ROOT / "runs" / f"{dataset}_{model}_seed42"
            current = read_json(location / "summary.json")
            if model == "B0_residue_mean_mlp":
                expected = stage3["datasets"][dataset]["baseline_runs"][model]["summary_sha256"]
            elif model == "V1_local":
                expected = stage4["datasets"][dataset]["summary_sha256"]
            else:
                expected = sha256_file(location / "summary.json")
            if sha256_file(location / "summary.json") != expected:
                raise ValueError(f"Frozen reference changed: {dataset}/{model}")
            predictions_by_model[model] = checked_predictions(location, dataset, current)
            summaries[model] = current
            per_fold = pd.read_csv(location / "fold_metrics.csv")
            for fold_number, group in predictions_by_model[model].groupby("fold"):
                p = group.probability.to_numpy()
                probability_diagnostics.append({"dataset": dataset, "model_id": model, "fold": int(fold_number), "n": len(group),
                    "mean_probability": float(p.mean()), "std_probability": float(p.std()), "minimum_probability": float(p.min()),
                    "maximum_probability": float(p.max()), "mean_probability_negative": float(group.loc[group.label == 0, "probability"].mean()),
                    "mean_probability_positive": float(group.loc[group.label == 1, "probability"].mean()),
                    "extreme_probability_fraction": float(((p <= 0.01) | (p >= 0.99)).mean()),
                    "within_fold_auc": float(per_fold.loc[per_fold.fold == fold_number, "auc"].iloc[0])})
            comparisons.append({"dataset": dataset, "model_id": model, "seed": 42,
                                **{k: current["oof_metrics"][k] for k in METRIC_KEYS},
                                "mean_validation_auc": float(per_fold.auc.mean()), "fold_auc_std": float(per_fold.auc.std(ddof=1)),
                                "parameters": current["trainable_params"], "evaluation": "training_fivefold_OOF"})
        delta = {k: summary["oof_metrics"][k] - summaries[MODELS[0]]["oof_metrics"][k] for k in METRIC_KEYS}
        base = predictions_by_model[MODELS[0]]
        full = predictions_by_model["V4_full"]
        y = base.label.to_numpy()
        base_correct = (base.probability.to_numpy() > 0.5) == y
        full_correct = (full.probability.to_numpy() > 0.5) == y
        transition = {"dataset": dataset, "both_correct": int((base_correct & full_correct).sum()),
                      "both_wrong": int((~base_correct & ~full_correct).sum()),
                      "only_full_correct": int((~base_correct & full_correct).sum()),
                      "only_baseline_correct": int((base_correct & ~full_correct).sum())}
        transitions.append(transition)
        baseline_fold_auc = float(pd.read_csv(PROJECT_ROOT / "runs" / f"{dataset}_B0_residue_mean_mlp_seed42" / "fold_metrics.csv").auc.mean())
        full_fold_auc = float(pd.read_csv(folder / "fold_metrics.csv").auc.mean())
        report["datasets"][dataset] = {"verification": verification, "summary_sha256": sha256_file(folder / "summary.json"),
            "prediction_sha256": sha256_file(folder / "oof_predictions.csv"), "delta_vs_mean_baseline": delta, "error_transitions": transition,
            "primary_mean_validation_auc": full_fold_auc, "baseline_mean_validation_auc": baseline_fold_auc,
            "primary_mean_validation_auc_delta": full_fold_auc - baseline_fold_auc}
        for fold in range(1, 6):
            history = pd.read_csv(folder / f"fold_{fold}" / "history.csv")
            axes[row, 0].plot(history.epoch, history.train_loss, label=f"Fold {fold}", linewidth=1.2)
            axes[row, 1].plot(history.epoch, history.val_auc, label=f"Fold {fold}", linewidth=1.2)
        axes[row, 0].set(title=f"{dataset}: training BCE", xlabel="Epoch", ylabel="Loss")
        axes[row, 1].set(title=f"{dataset}: validation AUC", xlabel="Epoch", ylabel="AUC")
        for ax in axes[row]:
            ax.grid(alpha=.25)
            ax.legend(fontsize=8)
    fig.savefig(PROJECT_ROOT / "artifacts" / "full_cv_learning_curves.png", dpi=160)
    plt.close(fig)
    table = pd.DataFrame(comparisons)
    table.to_csv(PROJECT_ROOT / "artifacts" / "full_cv_comparison.csv", index=False)
    pd.DataFrame(transitions).to_csv(PROJECT_ROOT / "artifacts" / "full_cv_error_transitions.csv", index=False)
    pd.DataFrame(probability_diagnostics).to_csv(PROJECT_ROOT / "artifacts" / "full_cv_probability_diagnostics.csv", index=False)
    archive = PROJECT_ROOT / "artifacts" / "full_cv_source"
    for relative, expected in report["source_hashes"].items():
        if sha256_file(PROJECT_ROOT / relative) != expected:
            raise ValueError("Implementation changed during analysis")
        write_frozen(archive / relative, (PROJECT_ROOT / relative).read_bytes())
    write_frozen(archive / "manifest.json", json_bytes(report["source_hashes"]))
    report["source_archive"] = str(archive)
    report["primary_metric_improved_on_all_datasets"] = all(x["primary_mean_validation_auc_delta"] > 0 for x in report["datasets"].values())
    report["independent_test_candidate_locked"] = False
    write_json(PROJECT_ROOT / "artifacts" / "full_cv_verification.json", report)
    lines = ["# 完整模型首次正式五折结果", "", "三个数据集分别训练，固定种子42、原有五折、阈值0.50；独立测试未评价。", "", "## 训练集折外结果", "", "| 数据集 | 模型 | Accuracy (%) | Sensitivity (%) | Specificity (%) | MCC | OOF AUC (%) | 平均折内验证AUC (%) |", "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for r in table.itertuples():
        lines.append(f"| {r.dataset} | {r.model_id} | {r.accuracy*100:.2f} | {r.sensitivity*100:.2f} | {r.specificity*100:.2f} | {r.mcc:.4f} | {r.auc*100:.2f} | {r.mean_validation_auc*100:.2f} |")
    lines += ["", "## 相对均值基线的变化", "", "| 数据集 | Accuracy变化（百分点） | MCC变化 | 汇总OOF AUC变化（百分点） | 主指标平均折AUC变化（百分点） |", "| --- | ---: | ---: | ---: | ---: |"]
    for dataset in DATASETS:
        entry = report["datasets"][dataset]
        delta = entry["delta_vs_mean_baseline"]
        lines.append(f"| {dataset} | {delta['accuracy']*100:+.2f} | {delta['mcc']:+.4f} | {delta['auc']*100:+.2f} | {entry['primary_mean_validation_auc_delta']*100:+.2f} |")
    lines += ["", "## 解读边界", "", "- 本表是训练集内部CV/OOF，不能直接声称超过BiToxNet Table 1的独立测试结果。",
              "- 模型选择主指标为平均折内验证AUC，同时完整报告池化OOF AUC与固定阈值指标。不同折概率尺度不同，二者不必相同。",
              "- 同一验证折参与早停，且方法开发已参考训练集验证结果，因此这些CV结果是开发评价；最终泛化需要锁定方案后独立测试。",
              "- 当前仅主种子42，尚不能据此声称多种子稳定性。",
              "- B0和V1使用已核验并冻结的历史结果，未重复训练。",
              "- 同时报告负结果，不通过挑选种子、阈值或测试样本改善指标。",
              "", "## 输出", "", "`artifacts/full_cv_verification.json`：15个完整模型折的重载与指标核验。",
              "`artifacts/full_cv_comparison.csv`：完整精度对照。", "`artifacts/full_cv_error_transitions.csv`：B0和完整模型的错误变化。",
              "`artifacts/full_cv_probability_diagnostics.csv`：逐折概率范围、正负类均值及极端概率比例，用于检查跨折概率尺度；该诊断不修改预测或阈值。",
              "`artifacts/full_cv_learning_curves.png`：各折训练损失和验证AUC。", "", "## 后续单折消融", "",
              "预先登记在configs/full_cv_plan.json：仅在Combined固定第1折运行V3与V2，最多100轮并使用相同早停，检查类型残差和理化分支的作用。单折结果只作探索性分析，不作为稳定贡献的证明，也不重复每个模块的全量五折。"]
    (PROJECT_ROOT / "docs" / "FULL_MODEL_CV_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(table.to_string(index=False), flush=True)
    print("Formal V4 CV replay and comparison PASSED; independent test remains unused.", flush=True)


if __name__ == "__main__":
    main()
