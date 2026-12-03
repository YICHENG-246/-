# -*- coding: utf-8 -*-
"""
NeuroHiera 运行目录重载与一致性核对脚本 (scripts/verify_run.py)

验收核对内容：
1. 检查运行目录下必需文件是否齐全：
   `config.json`、`environment.json`、`provenance.json`、`fold_metrics.csv`、`oof_predictions.csv`、`summary.json`
   以及各折子目录 `fold_k/` 下的 `model.pt`、`scaler.joblib`、`history.csv`。
2. 核对 `provenance.json` 中记录的原始训练 CSV、640 维特征文件与折划分 CSV 的 SHA256 哈希，确保与磁盘文件完全一致，且确认未加载独立测试集。
3. 核对五折划分完整性：正式五折运行中，每条训练样本恰好有一个折外预测概率，各折训练与验证互斥且并集精确覆盖全部训练样本。
4. 逐折从磁盘重载 `scaler.joblib` 与 `model.pt`，对对应折的验证集原始 640 维特征重新执行标准化与前向推理，核对重载预测概率与 `oof_predictions.csv` 中保存值的最大绝对误差（要求 `<= 1e-6`）。
5. 使用重载预测概率独立复算每折与整体 OOF 的五项指标（Accuracy, Sensitivity, Specificity, MCC, AUC）及混淆矩阵（TN, FP, FN, TP），核对与 `fold_metrics.csv` 和 `summary.json` 的数值一致性（误差 `<= 1e-6`）。
6. 将完整核对报告保存至 `<run_dir>/verification_report.json`。

命令行示例（在工作区根目录执行）：
    & '.\\.envs\\bitoxnet\\python.exe' 'NeuroHiera\\scripts\\verify_run.py' --run-dir '<实际运行目录>'
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

SCRIPT_PATH = Path(__file__).resolve()
PROJECT_ROOT = SCRIPT_PATH.parent.parent if SCRIPT_PATH.parent.name == "scripts" else SCRIPT_PATH.parent
WORKSPACE_ROOT = PROJECT_ROOT.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(SCRIPT_PATH.parent) not in sys.path:
    sys.path.insert(0, str(SCRIPT_PATH.parent))

try:
    from src.engine import compute_binary_metrics, predict_with_reloaded_fold, resolve_device
except ImportError:
    from engine import compute_binary_metrics, predict_with_reloaded_fold, resolve_device

try:
    from scripts.train import (
        EXPECTED_TRAIN_COUNTS,
        locate_workspace_root,
        sha256_file,
        verify_and_load_training_data,
    )
except ImportError:
    from scripts.train import (
        EXPECTED_TRAIN_COUNTS,
        locate_workspace_root,
        sha256_file,
        verify_and_load_training_data,
    )


REQUIRED_TOP_FILES = [
    "config.json",
    "environment.json",
    "provenance.json",
    "fold_metrics.csv",
    "oof_predictions.csv",
    "summary.json",
]

REQUIRED_FOLD_FILES = [
    "model.pt",
    "scaler.joblib",
    "history.csv",
]

METRIC_KEYS = ["accuracy", "sensitivity", "specificity", "mcc", "auc"]
CM_KEYS = ["tn", "fp", "fn", "tp"]


def verify_run_directory(
    run_dir: Path,
    workspace_root: Optional[Path] = None,
    device_str: Optional[str] = None,
    tolerance: float = 1e-6,
) -> Dict[str, Any]:
    """核对指定运行目录的完整性、重载预测一致性与五项评价指标可复算性。"""
    run_dir = Path(run_dir).resolve()
    if not run_dir.is_dir():
        raise FileNotFoundError(f"运行目录不存在: {run_dir}")
    config_path = run_dir / "config.json"
    if config_path.is_file():
        candidate = json.loads(config_path.read_text(encoding="utf-8"))
        if candidate.get("model_id") in {"V2_hierarchical", "V3_physchem", "V4_full", "V6_routed"}:
            from src.full_engine import verify_full_run
            return verify_full_run(run_dir, device_str, tolerance)

    # 1. 检查顶层必需文件
    missing_top = [fname for fname in REQUIRED_TOP_FILES if not (run_dir / fname).is_file()]
    if missing_top:
        raise FileNotFoundError(f"运行目录缺少必需文件 {missing_top}: {run_dir}")

    with (run_dir / "config.json").open("r", encoding="utf-8") as f:
        config = json.load(f)
    if config.get("model_id") == "V1_local":
        from src.local_engine import verify_local_run
        return verify_local_run(run_dir, device_str, tolerance)
    with (run_dir / "provenance.json").open("r", encoding="utf-8") as f:
        saved_provenance = json.load(f)
    with (run_dir / "summary.json").open("r", encoding="utf-8") as f:
        summary = json.load(f)

    fold_metrics_df = pd.read_csv(run_dir / "fold_metrics.csv")
    oof_df = pd.read_csv(run_dir / "oof_predictions.csv")

    dataset_name = str(summary.get("dataset") or config.get("dataset"))
    is_smoke = bool(summary.get("is_smoke_run", config.get("is_smoke_run", False)))
    folds_executed: List[int] = [int(x) for x in summary.get("folds_executed", fold_metrics_df["fold"].tolist())]
    threshold = float(summary.get("threshold", config.get("training", {}).get("threshold", 0.50)))
    batch_size = int(config.get("training", {}).get("batch_size", 64))

    # 确认训练阶段未违规评估独立测试集
    if bool(saved_provenance.get("independent_test_loaded", False)) or bool(
        summary.get("independent_test_evaluated", False)
    ):
        raise AssertionError("检测到训练阶段加载或评价了独立测试集，违反阶段 2 验收协议！")

    ws_root = workspace_root or locate_workspace_root()
    clean_df, features, current_provenance = verify_and_load_training_data(
        workspace_root=ws_root,
        dataset_name=dataset_name,
        config=config,
    )

    # 2. 核对数据文件 SHA256 与 provenance.json 是否一致
    saved_raw_sha = saved_provenance.get("raw_train_csv", {}).get("sha256_bytes")
    curr_raw_sha = current_provenance["raw_train_csv"]["sha256_bytes"]
    if saved_raw_sha and saved_raw_sha != curr_raw_sha:
        raise AssertionError(
            f"原始训练 CSV 哈希与训练记录不一致: saved={saved_raw_sha} vs current={curr_raw_sha}"
        )

    saved_feature = saved_provenance["features"]
    if saved_feature != current_provenance["features"]:
        raise AssertionError("Training feature provenance changed")
    from src.data import load_folds
    from src.utils import PROJECT_ROOT as ROOT, sha256_file as file_hash
    locked_folds = load_folds(dataset_name, clean_df[["Sequence", "Label"]])
    saved_split = saved_provenance["fold_split_csv"]
    if file_hash(Path(saved_split["path"])) != saved_split["sha256_bytes"]:
        raise AssertionError("Fold file changed since training")
    import joblib
    from sklearn.preprocessing import StandardScaler
    for fold in folds_executed:
        train_idx = np.flatnonzero(locked_folds["fold"].to_numpy() != fold)
        actual = joblib.load(run_dir / f"fold_{fold}" / "scaler.joblib")
        expected = StandardScaler().fit(features[train_idx].astype(np.float64))
        if actual.n_samples_seen_ != len(train_idx) or not np.allclose(actual.mean_, expected.mean_, rtol=0, atol=1e-12) or not np.allclose(actual.var_, expected.var_, rtol=0, atol=1e-12):
            raise AssertionError("Scaler was not fitted on exactly the training fold")
    for row in oof_df.itertuples():
        if locked_folds.iloc[int(row.row_index)]["fold"] != int(row.fold):
            raise AssertionError("OOF row assigned to an incorrect validation fold")

    # 3. 核对 OOF 预测表的列与样本覆盖完整性
    required_oof_cols = {"row_index", "seq_sha256", "label", "fold", "probability"}
    missing_oof_cols = required_oof_cols - set(oof_df.columns)
    if missing_oof_cols:
        raise AssertionError(f"oof_predictions.csv 缺少必需列: {sorted(missing_oof_cols)}")

    if not is_smoke:
        expected_n = EXPECTED_TRAIN_COUNTS.get(dataset_name, len(clean_df))
        if len(oof_df) != expected_n:
            raise AssertionError(
                f"正式五折训练 oof_predictions.csv 行数 ({len(oof_df)}) 不等于训练集总样本数 ({expected_n})！"
            )
        if sorted(oof_df["row_index"].astype(int).tolist()) != list(range(expected_n)):
            raise AssertionError("正式五折训练 oof_predictions.csv 的 row_index 未精确覆盖每条训练样本恰一次！")
        if set(folds_executed) != {1, 2, 3, 4, 5}:
            raise AssertionError(f"正式五折训练必须完成 1..5 全部五折，当前为: {folds_executed}")

    device = resolve_device(device_str)
    recomputed_oof_probs = np.zeros(len(oof_df), dtype=np.float64)
    fold_verification_records: List[Dict[str, Any]] = []
    global_max_prob_diff = 0.0
    global_max_metric_diff = 0.0

    # 4. 逐折重载 scaler.joblib 和 model.pt，复算预测概率与指标
    for fold_idx in folds_executed:
        fold_dir = run_dir / f"fold_{fold_idx}"
        missing_fold_files = [f for f in REQUIRED_FOLD_FILES if not (fold_dir / f).is_file()]
        if missing_fold_files:
            raise FileNotFoundError(f"Fold {fold_idx} 目录缺少文件 {missing_fold_files}: {fold_dir}")

        history_df = pd.read_csv(fold_dir / "history.csv")
        if history_df.empty:
            raise AssertionError(f"Fold {fold_idx} 的 history.csv 为空！")

        oof_fold_mask = oof_df["fold"].to_numpy(dtype=np.int64) == int(fold_idx)
        if not np.any(oof_fold_mask):
            raise AssertionError(f"oof_predictions.csv 中未找到 fold={fold_idx} 的验证样本记录！")

        fold_sub_df = oof_df.loc[oof_fold_mask]
        row_indices = fold_sub_df["row_index"].to_numpy(dtype=np.int64)

        # 核对序列哈希与标签完全对齐
        if fold_sub_df["seq_sha256"].astype(str).tolist() != clean_df.iloc[row_indices]["seq_sha256"].tolist():
            raise AssertionError(f"Fold {fold_idx} 的 seq_sha256 与原始 train.csv 对应行不一致！")
        if not np.array_equal(
            fold_sub_df["label"].to_numpy(dtype=np.int64),
            clean_df.iloc[row_indices]["Label"].to_numpy(dtype=np.int64),
        ):
            raise AssertionError(f"Fold {fold_idx} 的 label 与原始 train.csv 对应行不一致！")

        x_val_raw = features[row_indices]
        y_val = fold_sub_df["label"].to_numpy(dtype=np.int64)
        saved_probs = fold_sub_df["probability"].to_numpy(dtype=np.float64)

        reloaded_probs, ckpt = predict_with_reloaded_fold(
            fold_dir=fold_dir,
            features_raw=x_val_raw,
            batch_size=batch_size,
            device=device,
        )
        recomputed_oof_probs[oof_fold_mask] = reloaded_probs

        max_prob_diff = float(np.max(np.abs(reloaded_probs - saved_probs)))
        global_max_prob_diff = max(global_max_prob_diff, max_prob_diff)
        if max_prob_diff > tolerance:
            raise AssertionError(
                f"Fold {fold_idx} 重载预测概率与 oof_predictions.csv 不一致: "
                f"max_abs_diff={max_prob_diff:.3e} > {tolerance:.1e}"
            )

        recomputed_fold_metrics = compute_binary_metrics(
            y_true=y_val,
            y_prob=reloaded_probs,
            threshold=threshold,
        )

        saved_fold_row = fold_metrics_df.loc[fold_metrics_df["fold"] == int(fold_idx)]
        if len(saved_fold_row) != 1:
            raise AssertionError(f"fold_metrics.csv 中 fold={fold_idx} 的记录数异常 ({len(saved_fold_row)})")
        saved_fold_dict = saved_fold_row.iloc[0].to_dict()

        fold_metric_diffs: Dict[str, float] = {}
        for mk in METRIC_KEYS:
            diff = abs(float(recomputed_fold_metrics[mk]) - float(saved_fold_dict[mk]))
            fold_metric_diffs[mk] = diff
            global_max_metric_diff = max(global_max_metric_diff, diff)
            if diff > tolerance:
                raise AssertionError(
                    f"Fold {fold_idx} 指标 {mk} 复算不一致: "
                    f"recomputed={recomputed_fold_metrics[mk]:.8f} vs saved={saved_fold_dict[mk]:.8f}"
                )

        for ck in CM_KEYS:
            if int(recomputed_fold_metrics[ck]) != int(saved_fold_dict[ck]):
                raise AssertionError(
                    f"Fold {fold_idx} 混淆矩阵项 {ck} 不一致: "
                    f"recomputed={recomputed_fold_metrics[ck]} vs saved={saved_fold_dict[ck]}"
                )

        fold_verification_records.append(
            {
                "fold": int(fold_idx),
                "n_val_samples": int(len(row_indices)),
                "best_epoch_in_ckpt": int(ckpt.get("best_epoch", -1)),
                "max_probability_abs_diff": max_prob_diff,
                "max_metric_abs_diff": float(max(fold_metric_diffs.values())),
                "recomputed_metrics": recomputed_fold_metrics,
            }
        )

    # 5. 复算整体 OOF 指标并与 summary.json 核对
    recomputed_oof_metrics = compute_binary_metrics(
        y_true=oof_df["label"].to_numpy(dtype=np.int64),
        y_prob=recomputed_oof_probs,
        threshold=threshold,
    )
    saved_oof_metrics = summary.get("oof_metrics", {})
    oof_metric_diffs: Dict[str, float] = {}
    for mk in METRIC_KEYS:
        diff = abs(float(recomputed_oof_metrics[mk]) - float(saved_oof_metrics[mk]))
        oof_metric_diffs[mk] = diff
        global_max_metric_diff = max(global_max_metric_diff, diff)
        if diff > tolerance:
            raise AssertionError(
                f"整体 OOF 指标 {mk} 复算不一致: "
                f"recomputed={recomputed_oof_metrics[mk]:.8f} vs saved={saved_oof_metrics[mk]:.8f}"
            )
    for ck in CM_KEYS:
        if int(recomputed_oof_metrics[ck]) != int(saved_oof_metrics[ck]):
            raise AssertionError(
                f"整体 OOF 混淆矩阵项 {ck} 不一致: "
                f"recomputed={recomputed_oof_metrics[ck]} vs saved={saved_oof_metrics[ck]}"
            )

    report = {
        "status": "PASSED",
        "run_dir": str(run_dir),
        "dataset": dataset_name,
        "model_id": summary.get("model_id", config.get("model_id")),
        "is_smoke_run": is_smoke,
        "folds_verified": folds_executed,
        "n_verified_samples": int(len(oof_df)),
        "tolerance": float(tolerance),
        "global_max_probability_abs_diff": float(global_max_prob_diff),
        "global_max_metric_abs_diff": float(global_max_metric_diff),
        "independent_test_untouched": True,
        "recomputed_oof_metrics": recomputed_oof_metrics,
        "fold_verifications": fold_verification_records,
    }

    report_path = run_dir / "verification_report.json"
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(f"\n{'=' * 78}")
    print(f"[VERIFY PASSED] 运行目录核对通过: {run_dir}")
    print(
        f"数据集: {dataset_name} | 核对折数: {folds_executed} | 样本数: {len(oof_df)} | "
        f"最大概率误差: {global_max_prob_diff:.3e} (阈值 <= {tolerance:.1e})"
    )
    print(
        f"复算 OOF 指标 -> Acc: {recomputed_oof_metrics['accuracy'] * 100:.2f}%, "
        f"Sen: {recomputed_oof_metrics['sensitivity'] * 100:.2f}%, "
        f"Spe: {recomputed_oof_metrics['specificity'] * 100:.2f}%, "
        f"MCC: {recomputed_oof_metrics['mcc']:.4f}, "
        f"AUC: {recomputed_oof_metrics['auc'] * 100:.2f}%"
    )
    print(f"核对报告已保存至: {report_path}")
    print(f"{'=' * 78}\n")
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="NeuroHiera 重载模型与预测/指标一致性核对脚本 (scripts/verify_run.py)"
    )
    parser.add_argument(
        "--run-dir",
        type=str,
        required=True,
        help="需要核对的实际运行目录路径（例如 NeuroHiera/runs/Peptide_B0_cached_mean_mlp_seed42）",
    )
    parser.add_argument(
        "--workspace-root",
        type=str,
        default=None,
        help="工作区根目录路径（默认自动向上查找包含 BiToxNet 的目录）",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="重载推理设备（如 cuda / cpu，默认自动检测）",
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=1e-6,
        help="允许的最大浮点绝对误差阈值（默认 1e-6）",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ws_root = locate_workspace_root(args.workspace_root) if args.workspace_root else None
    verify_run_directory(
        run_dir=Path(args.run_dir),
        workspace_root=ws_root,
        device_str=args.device,
        tolerance=float(args.tolerance),
    )


if __name__ == "__main__":
    main()
