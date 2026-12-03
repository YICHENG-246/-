"""Replay the two preregistered Combined fold-1 exploratory ablations."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
import pandas as pd

from src.full_engine import verify_full_run, METRIC_KEYS
from src.utils import PROJECT_ROOT, read_json, write_json, sha256_file, timestamp


def main():
    rows = []
    reports = {}
    folder = PROJECT_ROOT / "runs" / "Combined_V4_full_seed42"
    current = pd.read_csv(folder / "fold_metrics.csv").loc[lambda x: x.fold == 1].iloc[0]
    rows.append({"model_id": "V4_full", "dataset": "Combined", "fold": 1, "best_epoch": int(current.best_epoch), **{k: float(current[k]) for k in METRIC_KEYS}})
    for model in ("V3_physchem", "V2_hierarchical"):
        folder = PROJECT_ROOT / "runs" / "ablation" / f"Combined_{model}_fold1_seed42"
        reports[model] = verify_full_run(folder)
        cfg, summary = read_json(folder / "config.json"), read_json(folder / "summary.json")
        if cfg["runtime"] != {"mode": "single_fold_development", "folds": [1], "max_epochs": 100}:
            raise ValueError("Exploratory ablation must use fixed fold 1 and the same 100-epoch cap")
        if not summary["is_development_run"] or cfg["training"]["seed"] != 42:
            raise ValueError("Incorrect ablation mode or seed")
        row = pd.read_csv(folder / "fold_metrics.csv").iloc[0]
        rows.append({"model_id": model, "dataset": "Combined", "fold": 1, "best_epoch": int(row.best_epoch), **{k: float(row[k]) for k in METRIC_KEYS}})
    table = pd.DataFrame(rows)
    table.to_csv(PROJECT_ROOT / "artifacts" / "full_cv_single_fold_ablations.csv", index=False)
    report = {"created_at": timestamp(), "status": "passed", "evaluation": "exploratory_single_fold_not_full_CV", "dataset": "Combined",
              "fold": 1, "plan_sha256": sha256_file(PROJECT_ROOT / "configs" / "full_cv_plan.json"),
              "comparisons": rows, "verification": reports, "independent_test_evaluated": False,
              "limitation": "One fold and one seed; no stable causal or generalization claim"}
    write_json(PROJECT_ROOT / "artifacts" / "full_cv_ablation_verification.json", report)
    lines = ["", "## 实际单折探索性消融", "", "仅Combined固定第1折，种子42，100轮上限、相同早停与阈值；V4行来自正式CV的第1折，V3/V2单独训练。没有新增整套五折。", "",
             "| 模型 | 最佳轮数 | Accuracy (%) | Sensitivity (%) | Specificity (%) | MCC | AUC (%) |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for r in table.itertuples():
        lines.append(f"| {r.model_id} | {r.best_epoch} | {r.accuracy*100:.2f} | {r.sensitivity*100:.2f} | {r.specificity*100:.2f} | {r.mcc:.4f} | {r.auc*100:.2f} |")
    lines += ["", "V3移除类型残差头；V2进一步移除全局理化条件与融合，仍保留局部卷积、分层汇聚和均值旁路。", "",
              "结果只用于定位后续开发方向。单折、单种子且不同结构的随机初始化不保证共享参数逐元素相同，不能据此认定某模块具有稳定的因果增益。",
              "独立测试仍未评价。若完整模型没有稳定优于基线，应先在训练集内调整容量、正则化和融合策略，再考虑锁定最终方案。"]
    path = PROJECT_ROOT / "docs" / "FULL_MODEL_CV_REPORT.md"
    original = path.read_text(encoding="utf-8")
    heading = "\n## 实际单折探索性消融"
    if heading in original:
        original = original.split(heading)[0]
    path.write_text(original + "\n".join(lines) + "\n", encoding="utf-8")
    print(table.to_string(index=False), flush=True)
    print("Single-fold ablation replay PASSED; no additional five-fold CV and no independent test.", flush=True)


if __name__ == "__main__":
    main()
