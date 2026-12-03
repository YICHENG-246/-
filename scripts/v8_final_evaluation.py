"""Freeze all V8 Full ensembles, then explicitly test the original three datasets."""

import argparse
import gc
import os
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "cache/matplotlib"))
import numpy as np
import pandas as pd
import torch
from src.data import load_split, load_folds
from src.engine import compute_binary_metrics, set_global_seed
from src.lean_protocol import inner_partitions
from src.utils import read_json, write_json, write_frozen, json_bytes, sha256_file, sequence_hash, timestamp
from src.v8_data import V8Dataset, v8_loader, multilayer_root
from src.v8_engine import load_v8_ensemble
from v7_final_evaluation import predict_members

DATASETS = ("Protein", "Peptide", "Combined")
METRICS = ("accuracy", "sensitivity", "specificity", "mcc", "auc")


def verify_hashes(hashes):
    for relative, expected in hashes.items():
        if sha256_file(ROOT / relative) != expected:
            raise ValueError(f"Frozen V8 artifact changed: {relative}")


def freeze_v8(training_root, output):
    paper = read_json(ROOT / "configs/baseline.json")["evaluation_protocol"]["paper_table1_reference"]
    hashes, settings = {}, {}
    for d in DATASETS:
        folder = training_root / "V8_Full" / d
        cfg, summary, ensemble, provenance = (read_json(folder / name) for name in
            ("config.json", "summary.json", "ensemble.json", "provenance.json"))
        verify_hashes(provenance["sources"])
        hashes.update(provenance["sources"])
        if cfg["model_id"] != "V8_Full" or summary["folds"] != [1, 2, 3, 4, 5] or provenance["independent_test_loaded"]:
            raise ValueError("All V8_Full training-only folds must be complete")
        if ensemble["threshold"] != summary["threshold_selection"]["threshold"] or ensemble["source"] != "training_only_calibrated_oof":
            raise ValueError("V8 threshold source mismatch")
        paths = [folder / name for name in ("config.json", "summary.json", "ensemble.json", "provenance.json", "oof_predictions.csv")]
        for fold in range(1, 6):
            paths.extend(folder / f"fold_{fold}" / name for name in ("model.pt", "partitions.json", "calibration.json", "result.json"))
        hashes.update({p.relative_to(ROOT).as_posix(): sha256_file(p) for p in paths})
        settings[d] = {"threshold": ensemble["threshold"], "run_dir": folder.relative_to(ROOT).as_posix(), "paper": paper[d]}
    for relative in ("scripts/v8_final_evaluation.py", "scripts/extract_v8_embeddings.py", "scripts/v7_final_evaluation.py", "configs/baseline.json"):
        hashes[relative] = sha256_file(ROOT / relative)
    lock = {"phase": "v8_frozen_before_test", "created_at": timestamp(), "datasets": settings,
        "file_hashes": hashes, "test_fitting_allowed": False,
        "test_variant": "V8_Full preselected before any V8 test evaluation",
        "historical_test_feedback_disclosed": True}
    write_frozen(output / "evaluation_lock.json", json_bytes(lock))
    return lock


def audit_partitions(dataset, folder):
    frame = load_split(dataset)
    folds = load_folds(dataset, frame)
    cfg = read_json(folder / "config.json")
    audits = []
    for fold in range(1, 6):
        fitting, stopping, calibration = inner_partitions(frame, np.flatnonzero(folds.fold.to_numpy() != fold),
            dataset, cfg["training"]["seed"] + fold, **cfg["partitions"])
        parts = read_json(folder / f"fold_{fold}/partitions.json")
        for name, expected in (("fitting", fitting), ("stopping", stopping), ("calibration", calibration),
                               ("outer_validation", np.flatnonzero(folds.fold.to_numpy() == fold))):
            if parts[name] != expected.tolist():
                raise ValueError("V8 fitting/stopping/calibration partition mismatch")
        if read_json(folder / f"fold_{fold}/calibration.json")["rows"] != calibration.tolist():
            raise ValueError("V8 temperature used incorrect rows")
        checkpoint = torch.load(folder / f"fold_{fold}/model.pt", map_location="cpu", weights_only=True)
        if checkpoint["fold"] != fold or checkpoint["config"]["dataset"] != dataset or checkpoint["config"]["model_id"] != "V8_Full":
            raise ValueError("V8 checkpoint dataset/fold identity mismatch")
        micro = cfg["training"]["micro_batch_size"]
        # SingletonSafeBatchNorm deliberately does not update statistics for a
        # one-sample tail. All other fitting batches update exactly once.
        updates_per_epoch = (len(fitting) + micro - 1) // micro - int(len(fitting) % micro == 1)
        expected = updates_per_epoch * checkpoint["best_epoch"]
        counters = {key: int(value.item()) for key, value in checkpoint["model_state_dict"].items()
                    if key.endswith("num_batches_tracked")}
        if not counters or any(value != expected for value in counters.values()):
            raise ValueError("BatchNorm update count differs from fitting-only batches")
        audits.append({"fold": fold, "best_epoch": checkpoint["best_epoch"],
                       "fitting_rows": len(fitting), "expected_batchnorm_updates": expected, "observed": counters})
    return audits


def generate_report(output, results, training_root):
    rows, supplement = [], []
    lines = ["# V8 与原文及 V7：相同原独立测试集对比", "", f"完成时间：{timestamp()}", "",
        "V8 是方案指定的六层 ESM2 + Mean/Std 锚点 + 空洞卷积 + FiLM + 原型 MIL + 乘性交互 Full 版本。",
        "已执行单层 A0/A1/A2 与六层 Full 的三个数据集五折训练。正式测试版本在训练前指定为 Full，不按测试成绩选版本。", "",
        "## 原独立测试结果", "", "除 MCC 外显示为百分比；差值为 V8 减原文，百分比指标差值单位为百分点。", "",
        "| 数据集 | 方法 | Accuracy (%) | Sensitivity (%) | Specificity (%) | MCC | AUC (%) |",
        "|---|---|---:|---:|---:|---:|---:|"]
    v7_root = ROOT / "runs/final/V7_Full_20261119_125830"
    for d in DATASETS:
        r, paper = results[d], results[d]["paper_reference"]
        v7 = read_json(v7_root / d / "test_result.json")["metrics"]
        delta = {k: r["metrics"][k] - paper[k] for k in METRICS}
        for method, values in (("BiToxNet 原文", paper), ("V7 实测", v7), ("V8 实测", r["metrics"]), ("V8−原文", delta)):
            rows.append({"dataset": d, "method": method, **{k: values[k] for k in METRICS}})
            formatted = [f"{values[k]:+.4f}" if k == "mcc" and method == "V8−原文" else
                f"{100*values[k]:+.2f}" if method == "V8−原文" else
                f"{values[k]:.4f}" if k == "mcc" else f"{100*values[k]:.2f}" for k in METRICS]
            lines.append("| " + " | ".join([d, method, *formatted]) + " |")
        for name, m in (("OOF_balanced_primary", r["metrics"]), ("fixed_0.5", r["fixed_05_metrics"]), ("paper_threshold", r["paper_threshold_metrics"])):
            supplement.append({"dataset": d, "evaluation": name, **m})
    pd.DataFrame(rows).to_csv(output / "paper_v7_v8_comparison.csv", index=False)
    pd.DataFrame(supplement).to_csv(output / "threshold_supplement.csv", index=False)
    lines += ["", "## 阈值与样本数", "", "| 数据集 | 测试数 | V8 OOF 阈值 | 原文阈值 | OOF 平衡约束满足 |",
        "|---|---:|---:|---:|---|"]
    for d in DATASETS:
        selection = read_json(training_root / "V8_Full" / d / "summary.json")["threshold_selection"]
        lines.append(f"| {d} | {results[d]['metrics']['n_samples']} | {results[d]['threshold']:.3f} | {results[d]['paper_reference']['paper_threshold']:.2f} | {selection['constraint_met']} |")
    lines += ["", "OOF 上的 |敏感度−特异度|≤5% 约束不保证在测试集继续成立。阈值未用测试标签调节。", "",
        "## 五折消融结果", "", "| 配置 | 数据集 | AUC Mean±SD | MCC Mean±SD（0.5） | 校准 pooled OOF AUC | 参数量 |",
        "|---|---|---|---|---:|---:|"]
    ablations = []
    for variant in ("V8_A0", "V8_A1", "V8_A2", "V8_Full"):
        for d in DATASETS:
            s = read_json(training_root / variant / d / "summary.json")
            auc, mcc = s["fold_mean_sd"]["auc"], s["fold_mean_sd"]["mcc"]
            lines.append(f"| {variant} | {d} | {auc['mean']:.4f}±{auc['sd']:.4f} | {mcc['mean']:.4f}±{mcc['sd']:.4f} | {s['fixed_threshold_metrics']['auc']:.4f} | {s['trainable_parameters']} |")
            ablations.append({"variant": variant, "dataset": d, "auc_mean": auc["mean"], "auc_sd": auc["sd"],
                "mcc_mean": mcc["mean"], "mcc_sd": mcc["sd"], "pooled_auc": s["fixed_threshold_metrics"]["auc"], "parameters": s["trainable_parameters"]})
    pd.DataFrame(ablations).to_csv(output / "cv_ablations.csv", index=False)
    amplitude_file = training_root / "training_layer_amplitude_summary.csv"
    if amplitude_file.exists():
        amplitude = pd.read_csv(amplitude_file)
        lines += ["", "## 多层特征幅值审计（仅训练数据）", "",
            "在32条固定抽取的训练序列上，各层特征的均方根幅值差异较大。下面是每层 RMS 的样本均值。", "",
            "| ESM2 层 | 平均 RMS |", "|---|---:|"]
        lines += [f"| {int(row['layer'])} | {row['mean']:.5f} |" for _, row in amplitude.iterrows()]
        lines += ["", "方案的直接加权混合没有做逐层尺度对齐，因此 softmax 权重本身不等于各层的实际贡献。",
            "第27层与第30层约23倍的幅值差异，是 Full 性能退化的一个可检验候选原因；尚未执行逐层归一化控制实验，不能据此断言唯一原因。",
            "本轮保留方案的原始混合公式，没有在查看测试结果后更换结构。"]
    buckets, health, layer_weights = [], [], []
    for variant in ("V8_A0", "V8_A1", "V8_A2", "V8_Full"):
        for d in DATASETS:
            folder = training_root / variant / d
            predictions = pd.read_csv(folder / "oof_predictions.csv")
            for name, selected in (("L<=50", predictions.length <= 50),
                ("50<L<=150", (predictions.length > 50) & (predictions.length <= 150)),
                ("L>150", predictions.length > 150)):
                subset = predictions.loc[selected]
                if len(subset) and subset.label.nunique() == 2:
                    metrics = compute_binary_metrics(subset.label, subset.probability, .5)
                    buckets.append({"variant": variant, "dataset": d, "bucket": name,
                                    "error_rate": 1 - metrics["accuracy"], **metrics})
            for fold in range(1, 6):
                result = read_json(folder / f"fold_{fold}/result.json")
                h = pd.read_csv(folder / f"fold_{fold}/history.csv")
                best = h.loc[h.epoch == result["best_epoch"]].iloc[0]
                health.append({"variant": variant, "dataset": d, "fold": fold,
                    "best_epoch": int(result["best_epoch"]), "epochs_ran": result["epochs_ran"],
                    "fitting_bce_at_best": float(best.fitting_bce), "stopping_bce_at_best": float(best.stopping_bce),
                    "bce_gap_at_best": float(best.stopping_bce - best.fitting_bce),
                    "prototype_diversity_loss": result["prototype_diversity_loss"]})
                if variant == "V8_Full":
                    weights = read_json(folder / f"fold_{fold}/layer_weights.json")
                    initial_global = np.exp(np.linspace(-.5, .5, 6))
                    initial_global /= initial_global.sum()
                    for route in ("global", "local"):
                        for layer_index, layer in enumerate(weights["layers"]):
                            initial = float(initial_global[layer_index]) if route == "global" else 1 / 6
                            layer_weights.append({"dataset": d, "fold": fold, "route": route,
                                "layer": layer, "weight": weights[route][layer_index], "initial_weight": initial,
                                "change_from_initial": weights[route][layer_index] - initial})
    for d in DATASETS:
        predictions = pd.read_csv(ROOT / "runs/v7_full_20261119_125830" / d / "oof_predictions.csv")
        for name, selected in (("L<=50", predictions.length <= 50),
            ("50<L<=150", (predictions.length > 50) & (predictions.length <= 150)), ("L>150", predictions.length > 150)):
            subset = predictions.loc[selected]
            if len(subset) and subset.label.nunique() == 2:
                metrics = compute_binary_metrics(subset.label, subset.probability, .5)
                buckets.append({"variant": "V7_Full", "dataset": d, "bucket": name,
                                "error_rate": 1 - metrics["accuracy"], **metrics})
    pd.DataFrame(buckets).to_csv(output / "cv_length_buckets.csv", index=False)
    pd.DataFrame(health).to_csv(output / "checkpoint_health.csv", index=False)
    pd.DataFrame(layer_weights).to_csv(output / "learned_layer_weights.csv", index=False)
    # Independent training-OOF diagnostic: prototype use is not established by
    # the (data-independent) orthogonality loss alone. No fitting or selection.
    activation_records = []
    with torch.inference_mode():
        from src.local_engine import move_inputs
        for d in DATASETS:
            view = V8Dataset(d, 6, "train")
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            view.prepare_device_cache(device)
            members, _ = load_v8_ensemble(training_root / "V8_Full" / d, device)
            folds = load_folds(d, view.frame)
            for fold, (model, _, _) in enumerate(members, start=1):
                scores, labels = [], []
                validation = np.flatnonzero(folds.fold.to_numpy() == fold)
                for b in v8_loader(view, validation, 16):
                    _, aux = model(move_inputs(b, device), return_aux=True)
                    scores.extend(aux["proto_scores"].cpu().numpy())
                    labels.extend(b["labels"].long().tolist())
                scores, labels = np.asarray(scores), np.asarray(labels)
                for label in (0, 1):
                    subset = scores[labels == label]
                    winners = np.argmax(subset, axis=1)
                    for prototype in range(12):
                        activation_records.append({"dataset": d, "fold": fold, "label": label,
                            "prototype": prototype + 1, "n_samples": len(subset),
                            "top1_count": int(np.sum(winners == prototype)),
                            "top1_fraction": float(np.mean(winners == prototype)),
                            "mean_similarity_score": float(subset[:, prototype].mean())})
            del members, view
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
    pd.DataFrame(activation_records).to_csv(output / "validation_prototype_activation.csv", index=False)
    lines += ["", "## 实施细节和解释边界", "",
        "- 原始五折、训练子集、早停子集和校准子集与 V7 的种子及比例相同。BatchNorm 的运行统计仅在拟合子集训练批次更新，评价使用 eval 模式。",
        "- 训练采用 AdamW、3 轮 warmup 后余弦学习率、标签平滑 0.05、原型多样性正则 0.05、梯度裁剪 1.0。没有测试反馈驱动的超参数追加搜索。",
        "- 六层特征为 ESM2 层 [6,12,18,24,27,30]，冻结权重、float32 前向、去除所有特殊/填充符号、1000/750 重叠窗口以 float32 合并后存 float16，训练批次转回 float32。旧的单层 float32 缓存未改动。",
        "- 单层 A2 与 Full 同时存在层数和缓存存储精度差异；不能把两者全部差值严格归于层数。",
        "- 方案代码中的 softmax 原型池化不是真正的离散 Top-k，也不是数学上严格长度不变；此处忠实保留 softmax 形式，不作完全消除长度稀释的保证。",
        "- 残基注意力、原型相似度图和 Cys 比例仅为探索分析；没有功能位点真值，不能宣称已验证毒力环、因果位点或药效团。导出图位于各折 validation_residue_maps.json。",
        "- V8 是依据已看过 V6/V7 原测试结果提出的结构，因此本报告为披露历史测试反馈后的同集复测，不是全新盲测。",
        "- Combined 是 Protein/Peptide 测试集的并集，不能当作第三个独立外部证据；原文数字为 Table 1 报告值，未重新训练原文模型。",
        "- 原文阈值下的 V8 补充指标位于 threshold_supplement.csv，主表始终用训练 OOF 平衡约束下的 MCC 阈值，不按测试表现切换口径。",
        "- 运行中一次 Windows 原生进程异常退出的失败现场已保留；使用相同模型、种子和超参数重试，正式统计仅使用完整跑完并通过重载核验的折结果。",
        "- 尚未执行方案中可选的十类描述符+RFE+B​​AN 对照，也没有外部功能注释或新外部测试集。", "",
        "原文指标来源：本地 BiToxNet_Wang_et_al_2026_BMC_Biology.pdf 第 4 页 Table 1，第 13 页阈值。"]
    (output / "V8_PAPER_TEST_COMPARISON.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), constrained_layout=True)
    for ax, d in zip(axes, DATASETS):
        for name, path in (("V7", v7_root / d / "test_predictions.csv"), ("V8", output / d / "test_predictions.csv")):
            p = pd.read_csv(path)
            fpr, tpr, _ = roc_curve(p.label, p.probability)
            auc = compute_binary_metrics(p.label, p.probability)["auc"]
            ax.plot(fpr, tpr, label=f"{name} AUC={auc:.4f}")
        ax.plot([0, 1], [0, 1], "--", color="gray", lw=1)
        ax.set(title=d, xlabel="False positive rate", ylabel="True positive rate", xlim=(0, 1), ylim=(0, 1.02))
        ax.legend(loc="lower right", fontsize=9)
        ax.grid(alpha=.2)
    fig.savefig(output / "test_roc_v7_v8.png", dpi=170)
    plt.close(fig)
    weights = pd.DataFrame(layer_weights)
    fig, axes = plt.subplots(3, 2, figsize=(10, 8), constrained_layout=True)
    for row, d in enumerate(DATASETS):
        for col, route in enumerate(("global", "local")):
            ax = axes[row, col]
            subset = weights.loc[(weights.dataset == d) & (weights.route == route)]
            pivot = subset.pivot(index="layer", columns="fold", values="weight")
            for fold in pivot.columns:
                ax.plot(pivot.index, pivot[fold], alpha=.25, lw=1)
            ax.plot(pivot.index, pivot.mean(axis=1), marker="o", label="learned fold mean")
            ax.plot(pivot.index, subset.groupby("layer").initial_weight.first(), ls="--", color="gray", label="initial")
            ax.set(title=f"{d} / {route}", xlabel="ESM2 hidden layer", ylabel="Mixture weight")
            ax.legend(fontsize=7)
    fig.savefig(output / "learned_layer_weights.png", dpi=160)
    plt.close(fig)
    for d in DATASETS:
        examples = read_json(training_root / "V8_Full" / d / "fold_1/validation_residue_maps.json")
        example = next(e for e in examples if e["label"] == 1)
        positions = np.arange(1, len(example["sequence"]) + 1)
        fig, axes = plt.subplots(2, 1, figsize=(10, 4), sharex=True, constrained_layout=True)
        axes[0].plot(positions, example["mil_attention"])
        axes[0].set(title=f"{d}: exploratory validation attention (not causal attribution)", ylabel="MIL weight")
        axes[1].plot(positions, example["residue_proto_similarity"], color="darkorange")
        axes[1].set(xlabel="Residue position (1-based)", ylabel="Prototype similarity")
        fig.savefig(output / f"validation_attention_{d}.png", dpi=150)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--phase", choices=["lock", "evaluate"], required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    training_root, output = args.training_root.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if args.phase == "lock":
        freeze_v8(training_root, output)
        print(f"{timestamp()} V8 all 15 Full models and thresholds frozen before test", flush=True)
        return
    lock = read_json(output / "evaluation_lock.json")
    verify_hashes(lock["file_hashes"])
    set_global_seed(42, deterministic=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    device, results = torch.device(args.device), {}
    for d in DATASETS:
        folder = training_root / "V8_Full" / d
        preprocessing_audit = audit_partitions(d, folder)
        members, threshold = load_v8_ensemble(folder, device)
        if threshold != lock["datasets"][d]["threshold"]:
            raise ValueError("Frozen V8 threshold changed")
        view = V8Dataset(d, 6, "test")
        if sha256_file(ROOT / "data/raw" / d / "test.csv") != sha256_file(ROOT.parent / "BiToxNet/Dataset" / d / "test.csv"):
            raise ValueError("Original test CSV differs from snapshot")
        if set(load_split(d).Sequence) & set(view.frame.Sequence):
            raise ValueError("Exact training/test overlap")
        batches = v8_loader(view, np.arange(len(view)), 16)
        predictions = predict_members(members, batches, device)
        if predictions.row_index.tolist() != list(range(len(view))) or predictions.label.tolist() != view.frame.Label.tolist():
            raise ValueError("V8 test prediction alignment mismatch")
        predictions["seq_sha256"] = [sequence_hash(s) for s in view.frame.Sequence]
        predictions["predicted_label"] = (predictions.probability > threshold).astype(int)
        subdir = output / d
        subdir.mkdir()
        predictions.to_csv(subdir / "test_predictions.csv", index=False)
        replay_members, _ = load_v8_ensemble(folder, device)
        replay = predict_members(replay_members, batches, device)
        difference = float(np.abs(replay.probability.to_numpy() - predictions.probability.to_numpy()).max())
        if difference > 1e-6:
            raise ValueError("V8 test checkpoint replay differs")
        paper = lock["datasets"][d]["paper"]
        y, p = predictions.label.to_numpy(), predictions.probability.to_numpy()
        result = {"dataset": d, "model_id": "V8_Full", "evaluation": "original_independent_test",
            "threshold": threshold, "metrics": compute_binary_metrics(y, p, threshold),
            "fixed_05_metrics": compute_binary_metrics(y, p, .5),
            "paper_threshold_metrics": compute_binary_metrics(y, p, paper["paper_threshold"]),
            "paper_reference": paper, "provenance": view.provenance, "reload_max_probability_difference": difference,
            "preprocessing_audit": preprocessing_audit,
            "historical_test_feedback_disclosed": True, "test_used_for_this_run_selection": False}
        write_json(subdir / "test_result.json", result)
        results[d] = result
        print(f"{timestamp()} V8 TEST {d}: {result['metrics']}", flush=True)
        del members, replay_members, batches, view
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    verify_hashes(lock["file_hashes"])
    generate_report(output, results, training_root)
    write_json(output / "verification.json", {"status": "PASSED", "models_verified": 15,
        "test_rows": {d: results[d]["metrics"]["n_samples"] for d in DATASETS},
        "maximum_probability_replay_difference": max(r["reload_max_probability_difference"] for r in results.values()),
        "no_test_fitting": True, "historical_test_feedback_disclosed": True})
    print(f"{timestamp()} ALL V8 ORIGINAL-TEST EVALUATIONS COMPLETE", flush=True)


if __name__ == "__main__":
    main()
