# -*- coding: utf-8 -*-
"""
NeuroHiera 阶段 2 基线训练入口脚本 (scripts/train.py)

支持功能：
1. 先进行试运行（`--smoke`：默认运行 2 折、每折最多 3 轮，输出至独立的 `runs/smoke/` 子目录）。
2. 正式进行五折交叉验证训练（`Protein`、`Peptide`、`Combined` 三个数据集，或 `--dataset ALL` 依次运行）。
3. 严格的数据完整性校验与溯源（核对原始 CSV 的 `Sequence`/`Label` 列、640 维特征对齐与 SHA256 哈希，绝不把标签作为特征，默认绝不加载独立测试集）。
4. 自动复用或生成确定性分层五折划分（`Combined` 按“标签 × 序列类型(L<=50 vs L>50)”联合分层），并保存至 `artifacts/splits/<Dataset>_folds.csv`。
5. 生成完整运行目录产物：
   - `config.json`、`environment.json`、`provenance.json`
   - `fold_metrics.csv`、`oof_predictions.csv`、`summary.json`
   - `fold_1/` ... `fold_5/`（含 `model.pt`、`scaler.joblib`、`history.csv`）

命令行示例（在工作区根目录执行）：
    & '.\\.envs\\bitoxnet\\python.exe' 'NeuroHiera\\scripts\\train.py' --dataset Peptide --model B0_cached_mean_mlp --smoke
    & '.\\.envs\\bitoxnet\\python.exe' 'NeuroHiera\\scripts\\train.py' --dataset Peptide --model B0_cached_mean_mlp
    & '.\\.envs\\bitoxnet\\python.exe' 'NeuroHiera\\scripts\\train.py' --dataset Protein --model B0_cached_mean_mlp
    & '.\\.envs\\bitoxnet\\python.exe' 'NeuroHiera\\scripts\\train.py' --dataset Combined --model B0_cached_mean_mlp
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

# 通过脚本自身位置解析 NeuroHiera 项目根目录与工作区根目录，不依赖当前 working directory
SCRIPT_PATH = Path(__file__).resolve()
PROJECT_ROOT = SCRIPT_PATH.parent.parent if SCRIPT_PATH.parent.name == "scripts" else SCRIPT_PATH.parent
WORKSPACE_ROOT = PROJECT_ROOT.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(SCRIPT_PATH.parent) not in sys.path:
    sys.path.insert(0, str(SCRIPT_PATH.parent))

try:
    from src.engine import (
        collect_environment_snapshot,
        compute_binary_metrics,
        resolve_device,
        run_single_fold,
        set_global_seed,
    )
    from src.models import build_model, count_parameters
except ImportError:
    from engine import (
        collect_environment_snapshot,
        compute_binary_metrics,
        resolve_device,
        run_single_fold,
        set_global_seed,
    )
    from models import build_model, count_parameters


EXPECTED_TRAIN_COUNTS: Dict[str, int] = {
    "Protein": 1240,
    "Peptide": 1403,
    "Combined": 2643,
}


def sha256_file(path: Path) -> str:
    """计算文件的原始字节 SHA256 哈希。"""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_file_lf_normalized(path: Path) -> str:
    """计算将 CRLF 归一化为 LF 后的文本 SHA256 哈希（兼容 Windows/Linux 换行差异）。"""
    raw_bytes = path.read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(raw_bytes).hexdigest()


def sha256_text(text: str) -> str:
    """计算 UTF-8 字符串的 SHA256 哈希。"""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def locate_workspace_root(explicit_root: Optional[str] = None) -> Path:
    """定位包含 BiToxNet 目录的工作区根目录。"""
    if explicit_root:
        p = Path(explicit_root).resolve()
        if (p / "BiToxNet").is_dir():
            return p
        raise FileNotFoundError(f"指定的 workspace-root 下未找到 BiToxNet 目录: {p}")

    for candidate in [WORKSPACE_ROOT, PROJECT_ROOT, Path.cwd().resolve(), Path.cwd().resolve().parent]:
        if (candidate / "BiToxNet").is_dir():
            return candidate

    return WORKSPACE_ROOT


def load_baseline_config(config_path: Optional[Path] = None, model_id: str = "B0_cached_mean_mlp") -> Dict[str, Any]:
    """加载 baseline.json 配置；若路径未指定则自动从 NeuroHiera/configs/baseline.json 查找。"""
    candidates: List[Path] = []
    if config_path is not None:
        if not Path(config_path).is_file():
            raise FileNotFoundError(config_path)
        candidates.append(Path(config_path).resolve())
    candidates.extend(
        [
            PROJECT_ROOT / "configs" / "baseline.json",
            SCRIPT_PATH.parent / "baseline.json",
            Path.cwd().resolve() / "configs" / "baseline.json",
        ]
    )

    for cand in candidates:
        if cand.is_file():
            with cand.open("r", encoding="utf-8") as f:
                cfg = json.load(f)
            if model_id not in {"B0_cached_mean_mlp", "B0_residue_mean_mlp"}:
                raise ValueError(f"Unsupported baseline model: {model_id}")
            cfg["model_id"] = model_id
            from src.utils import load_protocol
            protocol = load_protocol()
            if cfg["training"]["threshold"] != protocol["threshold"]:
                raise ValueError("Threshold must match locked protocol")
            cfg["training"]["early_stopping"]["min_delta"] = protocol["early_stopping"]["min_delta"]
            cfg["feature_source"]["type"] = "residue_cache_mean" if model_id == "B0_residue_mean_mlp" else "cached_esm2_mean"
            return cfg

    # 若配置文件尚未放置到 configs/ 目录，使用与 baseline.json 完全一致的内置默认配置
    return {
        "model_id": model_id,
        "architecture": "MeanEmbeddingMLP",
        "description": "Stage 2 baseline: Frozen 640-d ESM2 mean representation + in-fold StandardScaler + 2-hidden-layer MLP",
        "feature_source": {
            "type": "cached_esm2_mean",
            "backbone": "esm2_t30_150M_UR50D",
            "input_dim": 640,
            "derived_subdir": "BiToxNet/Derived",
            "raw_dataset_subdir": "BiToxNet/Dataset",
            "train_feature_file": "esm_train.csv",
            "train_metadata_file": "esm_train.json",
            "raw_train_file": "train.csv",
        },
        "preprocessing": {
            "scaler": "StandardScaler",
            "fit_scope": "train_fold_only",
            "with_mean": True,
            "with_std": True,
        },
        "model_params": {
            "input_dim": 640,
            "hidden_dims": [128, 64],
            "output_dim": 1,
            "dropout": 0.3,
            "activation": "gelu",
            "layer_norm_first_hidden": True,
            "layer_norm_second_hidden": False,
        },
        "training": {
            "seed": 42,
            "stability_seeds": [42, 2026, 3407],
            "n_splits": 5,
            "stratify_by_type_in_combined": True,
            "peptide_max_length": 50,
            "optimizer": "AdamW",
            "learning_rate": 0.001,
            "weight_decay": 0.0001,
            "batch_size": 64,
            "max_epochs": 100,
            "loss": "BCEWithLogitsLoss",
            "early_stopping": {
                "monitor": "val_auc",
                "mode": "max",
                "patience": 15,
                "min_delta": 0.0,
            },
            "threshold": 0.50,
            "threshold_rule": "probability > 0.50",
            "num_workers": 0,
            "pin_memory": True,
        },
        "smoke_test": {
            "max_folds": 2,
            "max_epochs": 3,
            "batch_size": 64,
        },
        "evaluation_protocol": {
            "evaluate_independent_test_during_train": False,
            "metrics": ["accuracy", "sensitivity", "specificity", "mcc", "auc"],
            "confusion_matrix_labels": [0, 1],
            "reload_verification_max_abs_diff": 1e-6,
        },
    }


def extract_640d_features_from_dataframe(
    esm_df: pd.DataFrame,
    raw_df: pd.DataFrame,
    esm_csv_path: Path,
    expected_dim: int = 640,
) -> Tuple[np.ndarray, List[str]]:
    """
    从 `esm_train.csv` 中安全提取 640 维数值特征，严格排除任何标签列、序列列或索引列。
    """
    # 若无表头导致第一行数据被误读为列名（行数比 raw_df 少 1），重新以 header=None 读取
    if len(esm_df) == len(raw_df) - 1:
        esm_df = pd.read_csv(esm_csv_path, header=None)
        esm_df.columns = [f"esm_{i}" for i in range(esm_df.shape[1])]

    if len(esm_df) != len(raw_df):
        raise ValueError(
            f"特征文件行数 ({len(esm_df)}) 与原始训练 CSV 行数 ({len(raw_df)}) 不一致: {esm_csv_path}"
        )

    # 若特征文件中带有 Sequence 列，强制校验与原始 CSV 逐行完全一致
    for seq_col in ["Sequence", "sequence", "seq"]:
        if seq_col in esm_df.columns:
            esm_seqs = esm_df[seq_col].astype(str).str.strip().tolist()
            raw_seqs = raw_df["Sequence"].astype(str).str.strip().tolist()
            if esm_seqs != raw_seqs:
                raise ValueError(f"{esm_csv_path} 中的 {seq_col} 列与原始训练 CSV 序列顺序不一致！")

    # 若特征文件中带有 Label 列，强制校验与原始 CSV 逐行一致，并随后将其彻底剔除出输入特征
    for lbl_col in ["Label", "label", "target", "y"]:
        if lbl_col in esm_df.columns:
            esm_lbls = esm_df[lbl_col].astype(int).to_numpy()
            raw_lbls = raw_df["Label"].astype(int).to_numpy()
            if not np.array_equal(esm_lbls, raw_lbls):
                raise ValueError(f"{esm_csv_path} 中的 {lbl_col} 列与原始训练 CSV 标签不一致！")

    excluded_names = {
        "sequence",
        "seq",
        "label",
        "target",
        "y",
        "id",
        "seq_id",
        "row_index",
        "index",
        "fold",
        "unnamed: 0",
    }

    candidate_cols = [c for c in esm_df.columns if str(c).strip().lower() not in excluded_names]
    if len(candidate_cols) == expected_dim + 1 and str(candidate_cols[0]).strip().lower().startswith("unnamed"):
        candidate_cols = candidate_cols[1:]

    if len(candidate_cols) != expected_dim:
        raise ValueError(
            f"排除非特征列后，期望得到 {expected_dim} 维 ESM2 特征，但在 {esm_csv_path} 中得到 {len(candidate_cols)} 列。"
        )

    feature_matrix = esm_df[candidate_cols].to_numpy(dtype=np.float32)
    if feature_matrix.shape != (len(raw_df), expected_dim):
        raise ValueError(
            f"特征矩阵形状异常: 期望 {(len(raw_df), expected_dim)}，实际 {feature_matrix.shape}"
        )
    if np.any(np.isnan(feature_matrix)) or np.any(np.isinf(feature_matrix)):
        raise ValueError(f"特征矩阵中包含 NaN 或 Inf: {esm_csv_path}")

    return feature_matrix, [str(c) for c in candidate_cols]


def verify_and_load_training_data(workspace_root, dataset_name, config):
    from src.features import load_training_features
    return load_training_features(dataset_name, config["model_id"])


def load_or_create_fold_splits(clean_df, dataset_name, n_splits=5, seed=42,
                               peptide_max_length=50, stratify_by_type_in_combined=True):
    from src.data import load_folds
    if n_splits != 5 or peptide_max_length != 50 or not stratify_by_type_in_combined:
        raise ValueError("Use the immutable stage-1 five-fold protocol")
    frame = clean_df[["Sequence", "Label"]].reset_index(drop=True)
    saved = load_folds(dataset_name, frame)
    path = PROJECT_ROOT / "artifacts" / "splits" / f"{dataset_name}_folds.csv"
    return saved["fold"].to_numpy(dtype=np.int64), path, sha256_file(path)


def prepare_run_directory(
    dataset_name: str,
    model_id: str,
    seed: int,
    smoke: bool,
    explicit_run_dir: Optional[str] = None,
    overwrite: bool = False,
) -> Path:
    """
    创建运行输出目录：
    - smoke 与正式运行使用严格区分的输出目录（`runs/smoke/...` vs `runs/...`）。
    - 避免静默覆盖已有正式实验结果。
    """
    if explicit_run_dir:
        run_dir = Path(explicit_run_dir).resolve()
    elif smoke:
        run_dir = PROJECT_ROOT / "runs" / "smoke" / f"{dataset_name}_{model_id}_seed{seed}"
    else:
        run_dir = PROJECT_ROOT / "runs" / f"{dataset_name}_{model_id}_seed{seed}"

    if run_dir.exists() and any(run_dir.iterdir()) and not smoke and not overwrite:
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        run_dir = run_dir.parent / f"{run_dir.name}_{timestamp}"

    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def run_dataset_experiment(
    dataset_name: str,
    model_id: str,
    workspace_root: Path,
    base_config: Dict[str, Any],
    smoke: bool = False,
    explicit_run_dir: Optional[str] = None,
    device_str: Optional[str] = None,
    overwrite: bool = False,
) -> Path:
    """执行单个数据集的 smoke 试运行或正式五折交叉验证训练。"""
    exp_start = time.time()
    config = copy.deepcopy(base_config)
    config["dataset"] = dataset_name
    config["model_id"] = model_id
    config["is_smoke_run"] = bool(smoke)

    train_cfg = config.get("training", {})
    seed = int(train_cfg.get("seed", 42))
    n_splits = int(train_cfg.get("n_splits", 5))
    threshold = float(train_cfg.get("threshold", 0.50))
    peptide_max_len = int(train_cfg.get("peptide_max_length", 50))
    stratify_by_type = bool(train_cfg.get("stratify_by_type_in_combined", True))

    if smoke:
        smoke_cfg = config.get("smoke_test", {})
        folds_to_run = list(range(1, int(smoke_cfg.get("max_folds", 2)) + 1))
        max_epochs_override = int(smoke_cfg.get("max_epochs", 3))
    else:
        folds_to_run = list(range(1, n_splits + 1))
        max_epochs_override = None

    set_global_seed(seed, deterministic=True)
    device = resolve_device(device_str)

    # 1. 加载并校验训练数据与 640 维特征
    clean_df, features, provenance = verify_and_load_training_data(
        workspace_root=workspace_root,
        dataset_name=dataset_name,
        config=config,
    )

    # 2. 加载或创建固定五折分层划分
    folds, split_path, split_sha256 = load_or_create_fold_splits(
        clean_df=clean_df,
        dataset_name=dataset_name,
        n_splits=n_splits,
        seed=seed,
        peptide_max_length=peptide_max_len,
        stratify_by_type_in_combined=stratify_by_type,
    )
    clean_df["fold"] = folds
    provenance["fold_split_csv"] = {
        "path": str(split_path),
        "sha256_bytes": split_sha256,
        "n_splits": int(n_splits),
        "seed": int(seed),
    }

    # 3. 准备输出目录并写入 config.json, environment.json, provenance.json
    run_dir = prepare_run_directory(
        dataset_name=dataset_name,
        model_id=model_id,
        seed=seed,
        smoke=smoke,
        explicit_run_dir=explicit_run_dir,
        overwrite=overwrite,
    )

    env_snapshot = collect_environment_snapshot(device=device)
    with (run_dir / "config.json").open("w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)
    with (run_dir / "environment.json").open("w", encoding="utf-8") as f:
        json.dump(env_snapshot, f, indent=2, ensure_ascii=False)
    with (run_dir / "provenance.json").open("w", encoding="utf-8") as f:
        json.dump(provenance, f, indent=2, ensure_ascii=False)

    mode_label = f"SMOKE ({len(folds_to_run)} folds, max {max_epochs_override} epochs)" if smoke else "5-FOLD CV"
    print(f"\n{'=' * 78}")
    print(f"[{dataset_name}] 启动 {model_id} 训练 | 模式: {mode_label} | 设备: {device}")
    print(f"运行输出目录: {run_dir}")
    print(f"{'=' * 78}")

    labels = clean_df["Label"].to_numpy(dtype=np.int64)
    oof_probs = np.full(len(clean_df), np.nan, dtype=np.float64)
    fold_metric_rows: List[Dict[str, Any]] = []
    best_epochs: List[int] = []
    total_params_count = 0
    trainable_params_count = 0

    for fold_idx in folds_to_run:
        val_mask = folds == fold_idx
        train_mask = ~val_mask

        # 严格校验当前折训练集与验证集互斥
        if np.any(train_mask & val_mask):
            raise RuntimeError(f"Fold {fold_idx} 训练集与验证集存在重叠样本！")

        x_train_raw = features[train_mask]
        y_train = labels[train_mask]
        x_val_raw = features[val_mask]
        y_val = labels[val_mask]

        fold_dir = run_dir / f"fold_{fold_idx}"
        fold_result = run_single_fold(
            fold=fold_idx,
            x_train_raw=x_train_raw,
            y_train=y_train,
            x_val_raw=x_val_raw,
            y_val=y_val,
            config=config,
            fold_dir=fold_dir,
            device=device,
            max_epochs_override=max_epochs_override,
        )

        oof_probs[val_mask] = fold_result["oof_probabilities"]
        best_epochs.append(int(fold_result["best_epoch"]))
        total_params_count = int(fold_result["total_params"])
        trainable_params_count = int(fold_result["trainable_params"])

        fm = fold_result["metrics"]
        fold_row = {
            "dataset": dataset_name,
            "model_id": model_id,
            "fold": int(fold_idx),
            "best_epoch": int(fold_result["best_epoch"]),
            "epochs_ran": int(fold_result["epochs_ran"]),
            "accuracy": float(fm["accuracy"]),
            "sensitivity": float(fm["sensitivity"]),
            "specificity": float(fm["specificity"]),
            "mcc": float(fm["mcc"]),
            "auc": float(fm["auc"]),
            "tn": int(fm["tn"]),
            "fp": int(fm["fp"]),
            "fn": int(fm["fn"]),
            "tp": int(fm["tp"]),
            "n_samples": int(fm["n_samples"]),
            "reload_max_abs_diff": float(fold_result["reload_max_abs_diff"]),
            "elapsed_seconds": float(fold_result["elapsed_seconds"]),
        }
        fold_metric_rows.append(fold_row)

        print(
            f"  Fold {fold_idx}/{n_splits} | Best Epoch: {fold_row['best_epoch']:3d} "
            f"| Acc: {fold_row['accuracy'] * 100:6.2f}% | Sen: {fold_row['sensitivity'] * 100:6.2f}% "
            f"| Spe: {fold_row['specificity'] * 100:6.2f}% | MCC: {fold_row['mcc']:6.4f} "
            f"| AUC: {fold_row['auc'] * 100:6.2f}% | ReloadDiff: {fold_row['reload_max_abs_diff']:.2e}"
        )

    # 保存 fold_metrics.csv
    fold_metrics_df = pd.DataFrame(fold_metric_rows)
    fold_metrics_df.to_csv(run_dir / "fold_metrics.csv", index=False)

    # 保存 oof_predictions.csv（仅包含已执行折的样本；正式五折训练时覆盖全部训练样本）
    evaluated_mask = ~np.isnan(oof_probs)
    if not smoke and not np.all(evaluated_mask):
        missing_count = int((~evaluated_mask).sum())
        raise RuntimeError(f"正式五折训练后仍有 {missing_count} 条训练样本未获得折外预测概率！")

    oof_df = pd.DataFrame(
        {
            "row_index": clean_df["row_index"].to_numpy(dtype=np.int64),
            "seq_id": clean_df["seq_id"].tolist(),
            "seq_sha256": clean_df["seq_sha256"].tolist(),
            "seq_length": clean_df["seq_length"].to_numpy(dtype=np.int64),
            "label": labels,
            "fold": folds,
            "probability": oof_probs,
            "prediction": np.where(
                evaluated_mask,
                (oof_probs > threshold).astype(np.int64),
                -1,
            ),
        }
    )
    if smoke:
        oof_df = oof_df.loc[evaluated_mask].reset_index(drop=True)
    oof_df.to_csv(run_dir / "oof_predictions.csv", index=False)

    # 计算整体折外（OOF）五项指标与各折均值/标准差
    overall_oof_metrics = compute_binary_metrics(
        y_true=oof_df["label"].to_numpy(dtype=np.int64),
        y_prob=oof_df["probability"].to_numpy(dtype=np.float64),
        threshold=threshold,
    )

    metric_names = ["accuracy", "sensitivity", "specificity", "mcc", "auc"]
    fold_mean_metrics = {m: float(fold_metrics_df[m].mean()) for m in metric_names}
    fold_std_metrics = {
        m: float(fold_metrics_df[m].std(ddof=1)) if len(fold_metrics_df) > 1 else 0.0
        for m in metric_names
    }
    median_best_epoch = int(round(float(np.median(best_epochs)))) if best_epochs else 1
    total_elapsed = float(time.time() - exp_start)

    paper_ref = (
        config.get("evaluation_protocol", {})
        .get("paper_table1_reference", {})
        .get(dataset_name, {})
    )

    summary_payload = {
        "dataset": dataset_name,
        "model_id": model_id,
        "architecture": config.get("architecture", "MeanEmbeddingMLP"),
        "is_smoke_run": bool(smoke),
        "seed": int(seed),
        "n_splits_total": int(n_splits),
        "folds_executed": folds_to_run,
        "n_evaluated_samples": int(len(oof_df)),
        "threshold": float(threshold),
        "threshold_rule": "probability > 0.50",
        "total_params": int(total_params_count),
        "trainable_params": int(trainable_params_count),
        "best_epochs_per_fold": best_epochs,
        "median_best_epoch": int(median_best_epoch),
        "oof_metrics": overall_oof_metrics,
        "fold_mean_metrics": fold_mean_metrics,
        "fold_std_metrics": fold_std_metrics,
        "max_reload_abs_diff": float(fold_metrics_df["reload_max_abs_diff"].max()),
        "total_elapsed_seconds": total_elapsed,
        "independent_test_evaluated": False,
        "paper_table1_independent_test_reference": paper_ref,
    }
    with (run_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2, ensure_ascii=False)

    print(f"{'-' * 78}")
    print(
        f"[{dataset_name}] OOF 汇总 ({len(oof_df)} 样本) | "
        f"Acc: {overall_oof_metrics['accuracy'] * 100:6.2f}% | "
        f"Sen: {overall_oof_metrics['sensitivity'] * 100:6.2f}% | "
        f"Spe: {overall_oof_metrics['specificity'] * 100:6.2f}% | "
        f"MCC: {overall_oof_metrics['mcc']:6.4f} | "
        f"AUC: {overall_oof_metrics['auc'] * 100:6.2f}% | "
        f"中位最佳轮数: {median_best_epoch}"
    )
    print(f"{'=' * 78}\n")
    return run_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="NeuroHiera 阶段 2 基线 (B0_cached_mean_mlp) 训练脚本：支持 smoke 试运行与正式五折交叉验证。"
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="Peptide",
        choices=["Protein", "Peptide", "Combined", "ALL"],
        help="目标数据集名称（Protein / Peptide / Combined，或 ALL 依次运行三个数据集）",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="V4_full",
        help="默认V4_full单折开发；支持V6_routed、V2/V3和已有B0/V1对照",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="配置文件路径（默认自动读取 NeuroHiera/configs/baseline.json）",
    )
    parser.add_argument(
        "--workspace-root",
        type=str,
        default=None,
        help="工作区根目录路径（默认自动向上查找包含 BiToxNet 的目录）",
    )
    parser.add_argument(
        "--run-dir",
        type=str,
        default=None,
        help="自定义运行输出目录（仅当 --dataset 为单个数据集时生效）",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="覆盖配置文件中的随机种子（默认 42）",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="运行设备（如 cuda / cpu，默认自动检测 GPU）",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="开启 smoke 试运行模式（仅运行 2 个折、每折最多 3 轮，输出至 runs/smoke/）",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="若目标正式运行目录已存在则直接覆盖（默认生成带时间戳的新目录以避免静默覆盖）",
    )
    parser.add_argument("--fivefold", action="store_true", help="完整模型显式开启正式五折；默认仅单折开发")
    parser.add_argument("--fold", type=int, choices=range(1, 6), default=None, help="完整模型开发验证折，默认1")
    parser.add_argument("--dev-epochs", type=int, default=None, help="完整模型短训练轮数，默认3")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.model in {"V2_hierarchical", "V3_physchem", "V4_full", "V6_routed"}:
        from src.full_engine import load_full_config, run_full_experiment
        if args.fivefold and (args.smoke or args.fold is not None or args.dev_epochs is not None):
            raise ValueError("--fivefold cannot be combined with development flags")
        config = load_full_config(args.model, args.config)
        if args.seed is not None:
            config["training"]["seed"] = args.seed
        datasets = ["Protein", "Peptide", "Combined"] if args.dataset == "ALL" else [args.dataset]
        if len(datasets) > 1 and args.run_dir:
            raise ValueError("--run-dir requires a single dataset")
        for dataset in datasets:
            run_full_experiment(dataset, config, args.fivefold, args.fold, args.dev_epochs, args.run_dir, args.device)
        return
    if args.fivefold or args.fold is not None or args.dev_epochs is not None:
        raise ValueError("New mode flags require V2_hierarchical/V3_physchem/V4_full/V6_routed")
    if args.model == "V1_local":
        from src.local_engine import load_local_config, run_local_experiment
        config = load_local_config(args.config)
        if args.seed is not None:
            config["training"]["seed"] = args.seed
        datasets = ["Protein", "Peptide", "Combined"] if args.dataset == "ALL" else [args.dataset]
        if len(datasets) > 1 and args.run_dir:
            raise ValueError("--run-dir requires a single dataset")
        for dataset in datasets:
            run_local_experiment(dataset, config, args.smoke, args.run_dir, args.device)
        return
    workspace_root = locate_workspace_root(args.workspace_root)
    config_path = Path(args.config) if args.config else None
    base_config = load_baseline_config(config_path=config_path, model_id=args.model)

    if args.seed is not None:
        base_config.setdefault("training", {})["seed"] = int(args.seed)

    datasets = ["Protein", "Peptide", "Combined"] if args.dataset == "ALL" else [args.dataset]
    if len(datasets) > 1 and args.run_dir is not None:
        raise ValueError("当 --dataset ALL 时不能指定单个 --run-dir。")

    for ds in datasets:
        run_dataset_experiment(
            dataset_name=ds,
            model_id=args.model,
            workspace_root=workspace_root,
            base_config=base_config,
            smoke=args.smoke,
            explicit_run_dir=args.run_dir,
            device_str=args.device,
            overwrite=args.overwrite,
        )


if __name__ == "__main__":
    main()
