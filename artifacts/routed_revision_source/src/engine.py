# -*- coding: utf-8 -*-
"""
NeuroHiera 训练、验证、早停、预测与权重持久化引擎 (src/engine.py)

核心职责：
1. 随机种子固定与确定性环境设置。
2. 五项核心评价指标计算（Accuracy, Sensitivity, Specificity, MCC, AUC）与固定标签顺序 [0, 1] 混淆矩阵。
3. 折内 StandardScaler 拟合与转换（严格仅在训练折 fit，在验证折 transform，杜绝统计信息泄漏）。
4. 单轮训练（BCEWithLogitsLoss + AdamW）与验证推理（严格 eval + inference_mode，验证后恢复 train）。
5. 基于验证集连续概率 AUC 的早停机制（patience=15），保存最佳模型权重 `model.pt`、标准化器 `scaler.joblib` 与训练轨迹 `history.csv`。
6. 重载已保存的最佳 checkpoint 与 scaler，生成折外验证概率并进行精度核对。
"""

from __future__ import annotations

import copy
import json
import math
import os
import platform
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix, matthews_corrcoef, roc_auc_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

try:
    from src.models import build_model, count_parameters
except ImportError:
    from models import build_model, count_parameters


def set_global_seed(seed: int = 42, deterministic: bool = True) -> None:
    """固定 Python、NumPy、PyTorch CPU/GPU 随机种子，保证实验可复现。"""
    seed = int(seed)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(2)
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    if deterministic and hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True)


def resolve_device(preferred: Optional[str] = None) -> torch.device:
    """解析计算设备，默认优先使用可用 CUDA GPU。"""
    if preferred is not None and preferred.strip().lower() not in {"", "auto"}:
        return torch.device(preferred)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def collect_environment_snapshot(device: Optional[torch.device] = None) -> Dict[str, Any]:
    """采集当前运行环境快照，用于写入运行目录的 environment.json。"""
    import sklearn

    dev = device or resolve_device()
    snapshot: Dict[str, Any] = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "pytorch_version": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_version": torch.version.cuda if torch.cuda.is_available() else None,
        "device_used": str(dev),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "scikit_learn_version": sklearn.__version__,
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        snapshot["gpu_total_memory_mib"] = int(round(props.total_memory / (1024 * 1024)))
    return snapshot


def compute_binary_metrics(y_true, y_prob, threshold=0.50):
    from src.metrics import binary_metrics
    result = binary_metrics(y_true, y_prob, threshold)
    return {**{k: result[k] for k in ("accuracy", "sensitivity", "specificity", "mcc", "auc", "threshold")},
            **result["confusion_matrix"], "n_samples": result["n"],
            "n_pos": int(np.sum(np.asarray(y_true) == 1)), "n_neg": int(np.sum(np.asarray(y_true) == 0))}


@dataclass
class EarlyStopper:
    """
    基于验证集 AUC 的早停控制器。
    当验证集指标连续 `patience` 轮未超过 `best_score + min_delta` 时触发早停。
    """

    patience: int = 15
    min_delta: float = 0.0
    mode: str = "max"

    def __post_init__(self) -> None:
        self.patience = int(self.patience)
        self.min_delta = float(self.min_delta)
        self.mode = str(self.mode).lower()
        if self.mode not in {"max", "min"}:
            raise ValueError(f"EarlyStopper mode 仅支持 'max' 或 'min'，当前为: {self.mode}")
        self.best_score: float = -math.inf if self.mode == "max" else math.inf
        self.best_epoch: int = 0
        self.counter: int = 0
        self.should_stop: bool = False

    def step(self, score: float, epoch: int) -> bool:
        """
        更新单轮验证集指标。

        返回:
            is_best: 当前轮是否刷新了最佳记录
        """
        if math.isnan(score):
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
            return False

        improved = (
            (score > self.best_score + self.min_delta)
            if self.mode == "max"
            else (score < self.best_score - self.min_delta)
        )
        if improved:
            self.best_score = float(score)
            self.best_epoch = int(epoch)
            self.counter = 0
            return True

        self.counter += 1
        if self.counter >= self.patience:
            self.should_stop = True
        return False


def train_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    """
    执行单个 epoch 的训练。
    网络输出原始 logit，直接交由 BCEWithLogitsLoss 计算损失，不重复调用 sigmoid。
    """
    model.train()
    total_loss = 0.0
    total_samples = 0

    for batch_x, batch_y in dataloader:
        batch_x = batch_x.to(device, non_blocking=True)
        batch_y = batch_y.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        logits = model(batch_x).view(-1)
        loss = criterion(logits, batch_y.view(-1))
        loss.backward()
        optimizer.step()

        batch_size = int(batch_x.size(0))
        total_loss += float(loss.item()) * batch_size
        total_samples += batch_size

    return float(total_loss / max(total_samples, 1))


@torch.no_grad()
def predict_With_loss(
    model: nn.Module,
    features_scaled: np.ndarray,
    labels: Optional[np.ndarray] = None,
    batch_size: int = 64,
    device: Optional[torch.device] = None,
) -> Tuple[np.ndarray, np.ndarray, Optional[float]]:
    """
    在 eval + no_grad 模式下对已标准化特征执行批量前向推理，并在结束后恢复模型原有训练/评估状态。

    参数:
        model: PyTorch 模型
        features_scaled: 已通过对应折 StandardScaler.transform 的二维特征数组 (N, D)
        labels: 可选真实标签数组 (N,)，若提供则同步计算 BCEWithLogitsLoss
        batch_size: 推理批大小
        device: 运行设备

    返回:
        (logits_np, probs_np, avg_loss)
    """
    dev = device or next(model.parameters()).device
    was_training = model.training
    model.eval()

    try:
        x_tensor = torch.as_tensor(features_scaled, dtype=torch.float32)
        if labels is not None:
            y_tensor = torch.as_tensor(labels, dtype=torch.float32)
            dataset = TensorDataset(x_tensor, y_tensor)
        else:
            dataset = TensorDataset(x_tensor)

        loader = DataLoader(
            dataset,
            batch_size=int(batch_size),
            shuffle=False,
            num_workers=0,
            pin_memory=(dev.type == "cuda"),
        )

        criterion = nn.BCEWithLogitsLoss(reduction="sum") if labels is not None else None
        total_loss = 0.0
        total_count = 0
        all_logits: List[np.ndarray] = []
        all_probs: List[np.ndarray] = []

        for batch in loader:
            bx = batch[0].to(dev, non_blocking=True)
            logits = model(bx).view(-1)
            probs = torch.sigmoid(logits)

            if criterion is not None and len(batch) > 1:
                by = batch[1].to(dev, non_blocking=True).view(-1)
                total_loss += float(criterion(logits, by).item())
                total_count += int(bx.size(0))

            all_logits.append(logits.detach().cpu().numpy().astype(np.float64))
            all_probs.append(probs.detach().cpu().numpy().astype(np.float64))

        logits_np = np.concatenate(all_logits, axis=0) if all_logits else np.empty(0, dtype=np.float64)
        probs_np = np.concatenate(all_probs, axis=0) if all_probs else np.empty(0, dtype=np.float64)
        avg_loss = float(total_loss / max(total_count, 1)) if criterion is not None else None
        return logits_np, probs_np, avg_loss
    finally:
        # 严格保证验证后恢复模型先前的训练状态
        model.train(was_training)


def save_fold_checkpoint(
    checkpoint_path: Path,
    model: nn.Module,
    config: Dict[str, Any],
    fold: int,
    best_epoch: int,
    best_val_auc: float,
    best_val_metrics: Dict[str, Any],
    seed: int,
) -> None:
    """保存单折最佳模型权重及重建所需的完整元数据。"""
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    model_cfg = model.get_config() if hasattr(model, "get_config") else config.get("model_params", {})
    payload = {
        "model_id": config.get("model_id", "B0_cached_mean_mlp"),
        "architecture": config.get("architecture", "MeanEmbeddingMLP"),
        "model_config": model_cfg,
        "config": copy.deepcopy(config),
        "fold": int(fold),
        "seed": int(seed),
        "best_epoch": int(best_epoch),
        "best_val_auc": float(best_val_auc),
        "best_val_metrics": copy.deepcopy(best_val_metrics),
        "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
    }
    torch.save(payload, checkpoint_path)


def load_fold_artifacts(
    fold_dir: Path,
    device: Optional[torch.device] = None,
) -> Tuple[nn.Module, StandardScaler, Dict[str, Any]]:
    """
    从指定折目录加载 `model.pt` 与 `scaler.joblib`，重建模型并置为 eval 模式。

    返回:
        (model, scaler, checkpoint_payload)
    """
    dev = device or resolve_device()
    ckpt_path = fold_dir / "model.pt"
    scaler_path = fold_dir / "scaler.joblib"

    if not ckpt_path.is_file():
        raise FileNotFoundError(f"未找到模型权重文件: {ckpt_path}")
    if not scaler_path.is_file():
        raise FileNotFoundError(f"未找到标准化器文件: {scaler_path}")

    checkpoint = torch.load(ckpt_path, map_location=dev, weights_only=True)
    config = checkpoint.get("config", {})
    if not config:
        config = {
            "model_id": checkpoint.get("model_id", "B0_cached_mean_mlp"),
            "architecture": checkpoint.get("architecture", "MeanEmbeddingMLP"),
            "model_params": checkpoint.get("model_config", {}),
        }

    model = build_model(config).to(dev)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()

    scaler: StandardScaler = joblib.load(scaler_path)
    return model, scaler, checkpoint


def predict_with_reloaded_fold(
    fold_dir: Path,
    features_raw: np.ndarray,
    batch_size: int = 64,
    device: Optional[torch.device] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    使用磁盘重载的 `scaler.joblib` 与 `model.pt` 对原始（未标准化）特征进行预测。

    返回:
        (probs_np, checkpoint_payload)
    """
    dev = device or resolve_device()
    model, scaler, ckpt = load_fold_artifacts(fold_dir=fold_dir, device=dev)
    features_scaled = scaler.transform(np.asarray(features_raw, dtype=np.float64)).astype(np.float32)
    _, probs_np, _ = predict_With_loss(
        model=model,
        features_scaled=features_scaled,
        labels=None,
        batch_size=batch_size,
        device=dev,
    )
    return probs_np, ckpt


def run_single_fold(
    fold: int,
    x_train_raw: np.ndarray,
    y_train: np.ndarray,
    x_val_raw: np.ndarray,
    y_val: np.ndarray,
    config: Dict[str, Any],
    fold_dir: Path,
    device: Optional[torch.device] = None,
    max_epochs_override: Optional[int] = None,
) -> Dict[str, Any]:
    """
    执行单折完整流程：
    1. 仅在训练折拟合 StandardScaler，并转换训练折与验证折特征；保存 `scaler.joblib`。
    2. 初始化模型、BCEWithLogitsLoss 与 AdamW 优化器。
    3. 逐轮训练并在验证集上评估连续概率 AUC，按 patience=15 执行早停并保存最佳 `model.pt`。
    4. 保存逐轮训练历史 `history.csv`。
    5. 从磁盘重载最佳 `model.pt` 与 `scaler.joblib`，生成最终折外验证概率并校验一致性。
    """
    fold_start = time.time()
    dev = device or resolve_device()
    fold_dir.mkdir(parents=True, exist_ok=True)

    train_cfg = config.get("training", {})
    base_seed = int(train_cfg.get("seed", 42))
    # 每折使用固定且可复现的种子初始化
    fold_seed = base_seed + int(fold)
    set_global_seed(fold_seed, deterministic=True)

    batch_size = int(train_cfg.get("batch_size", 64))
    max_epochs = int(max_epochs_override or train_cfg.get("max_epochs", 100))
    lr = float(train_cfg.get("learning_rate", 1e-3))
    weight_decay = float(train_cfg.get("weight_decay", 1e-4))
    threshold = float(train_cfg.get("threshold", 0.50))
    num_workers = int(train_cfg.get("num_workers", 0))
    pin_memory = bool(train_cfg.get("pin_memory", True)) and (dev.type == "cuda")

    es_cfg = train_cfg.get("early_stopping", {})
    patience = int(es_cfg.get("patience", 15))
    min_delta = float(es_cfg.get("min_delta", 0.0))

    # 1. 折内标准化：严格只在训练折 fit，验证折只 transform
    scaler = StandardScaler(with_mean=True, with_std=True)
    x_train_scaled = scaler.fit_transform(np.asarray(x_train_raw, dtype=np.float64)).astype(np.float32)
    x_val_scaled = scaler.transform(np.asarray(x_val_raw, dtype=np.float64)).astype(np.float32)

    scaler_path = fold_dir / "scaler.joblib"
    joblib.dump(scaler, scaler_path)

    # 2. 构造 DataLoader（使用确定性 Generator）
    train_generator = torch.Generator()
    train_generator.manual_seed(fold_seed)
    train_dataset = TensorDataset(
        torch.as_tensor(x_train_scaled, dtype=torch.float32),
        torch.as_tensor(y_train, dtype=torch.float32),
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        generator=train_generator,
    )

    # 3. 初始化模型、损失函数与优化器
    model = build_model(config).to(dev)
    total_params, trainable_params = count_parameters(model)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=weight_decay,
    )
    stopper = EarlyStopper(patience=patience, min_delta=min_delta, mode="max")

    ckpt_path = fold_dir / "model.pt"
    history_rows: List[Dict[str, Any]] = []
    best_val_probs_in_memory: Optional[np.ndarray] = None
    best_val_metrics: Optional[Dict[str, Any]] = None

    # 4. 训练与验证循环
    for epoch in range(1, max_epochs + 1):
        train_loss = train_one_epoch(
            model=model,
            dataloader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=dev,
        )

        # 验证阶段：predict_With_loss 内部强制 model.eval() + torch.no_grad()，并在退出时恢复 train 模式
        _, val_probs, val_loss = predict_With_loss(
            model=model,
            features_scaled=x_val_scaled,
            labels=y_val,
            batch_size=batch_size,
            device=dev,
        )
        val_metrics = compute_binary_metrics(y_true=y_val, y_prob=val_probs, threshold=threshold)
        val_auc = float(val_metrics["auc"])

        is_best = stopper.step(score=val_auc, epoch=epoch)
        if is_best or best_val_metrics is None:
            best_val_probs_in_memory = val_probs.copy()
            best_val_metrics = copy.deepcopy(val_metrics)
            save_fold_checkpoint(
                checkpoint_path=ckpt_path,
                model=model,
                config=config,
                fold=fold,
                best_epoch=epoch,
                best_val_auc=val_auc,
                best_val_metrics=val_metrics,
                seed=fold_seed,
            )

        current_lr = float(optimizer.param_groups[0]["lr"])
        history_rows.append(
            {
                "epoch": int(epoch),
                "train_loss": float(train_loss),
                "val_loss": float(val_loss) if val_loss is not None else float("nan"),
                "val_accuracy": float(val_metrics["accuracy"]),
                "val_sensitivity": float(val_metrics["sensitivity"]),
                "val_specificity": float(val_metrics["specificity"]),
                "val_mcc": float(val_metrics["mcc"]),
                "val_auc": float(val_auc),
                "lr": current_lr,
                "is_best": int(is_best),
            }
        )

        if stopper.should_stop:
            break

    history_df = pd.DataFrame(history_rows)
    history_path = fold_dir / "history.csv"
    history_df.to_csv(history_path, index=False)

    # 5. 从磁盘重载最佳权重与 scaler，生成最终折外验证概率并校验与内存最佳轮预测的一致性
    reloaded_probs, reloaded_ckpt = predict_with_reloaded_fold(
        fold_dir=fold_dir,
        features_raw=x_val_raw,
        batch_size=batch_size,
        device=dev,
    )
    reloaded_metrics = compute_binary_metrics(y_true=y_val, y_prob=reloaded_probs, threshold=threshold)

    max_abs_diff = (
        float(np.max(np.abs(reloaded_probs - best_val_probs_in_memory)))
        if best_val_probs_in_memory is not None
        else 0.0
    )
    if max_abs_diff > 1e-6:
        raise RuntimeError(
            f"Fold {fold} 重载模型预测与训练期最佳轮预测不一致: max_abs_diff={max_abs_diff:.3e} > 1e-6"
        )

    elapsed_sec = float(time.time() - fold_start)
    return {
        "fold": int(fold),
        "seed": int(fold_seed),
        "best_epoch": int(reloaded_ckpt["best_epoch"]),
        "epochs_ran": int(len(history_rows)),
        "stopped_early": bool(stopper.should_stop),
        "total_params": int(total_params),
        "trainable_params": int(trainable_params),
        "elapsed_seconds": elapsed_sec,
        "reload_max_abs_diff": max_abs_diff,
        "metrics": reloaded_metrics,
        "oof_probabilities": reloaded_probs,
    }