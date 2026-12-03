"""Evaluate frozen V7 ensembles on the original BiToxNet held-out datasets.

No training, feature selection, temperature fitting, or threshold fitting occurs.
Primary thresholds come from training OOF; paper thresholds are a preset supplement.
"""

import argparse
import gc
import os
import sys
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[1] / "cache/matplotlib"))
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import pandas as pd
import torch
from src.data import load_split, load_folds
from src.descriptors import sequence_descriptors, load_descriptors, SCHEMA_PATH
from src.engine import compute_binary_metrics, collect_environment_snapshot, set_global_seed
from src.features import cache_root, read_cached_residues, load_residue_means, EMBEDDING_CONFIG
from src.full_engine import full_loader
from src.lean_engine import load_lean_ensemble
from src.lean_protocol import inner_partitions
from src.local_engine import move_inputs
from src.utils import (read_json, write_json, write_frozen, json_bytes, sha256_file,
                       sequence_hash, sequence_order_hash, timestamp)

DATASETS = ("Protein", "Peptide", "Combined")
METRICS = ("accuracy", "sensitivity", "specificity", "mcc", "auc")


def verify_hashes(base, hashes):
    for relative, expected in hashes.items():
        if sha256_file(Path(base) / relative) != expected:
            raise ValueError(f"Frozen source/artifact changed: {relative}")


def freeze_evaluation(training_root, output):
    """Freeze every model and decision before loading any test rows for prediction."""
    status = read_json(training_root / "status.json")
    if status["status"] != "completed" or status["completed"] != list(DATASETS):
        raise ValueError("All three fivefold training jobs must be complete")
    paper = read_json(ROOT / "configs/baseline.json")["evaluation_protocol"]["paper_table1_reference"]
    hashes = {"scripts/v7_final_evaluation.py": sha256_file(__file__),
              "configs/baseline.json": sha256_file(ROOT / "configs/baseline.json"),
              "configs/embedding.json": sha256_file(EMBEDDING_CONFIG),
              "configs/descriptors.json": sha256_file(SCHEMA_PATH)}
    settings = {}
    for dataset in DATASETS:
        folder = training_root / dataset
        provenance, cfg, summary, ensemble = (read_json(folder / name) for name in
            ("provenance.json", "config.json", "summary.json", "ensemble.json"))
        verify_hashes(ROOT, provenance["sources"])
        hashes.update(provenance["sources"])
        if (cfg["model_id"] != "V7_Full" or summary["folds"] != [1, 2, 3, 4, 5]
                or summary["independent_test_evaluated"] or provenance["independent_test_loaded"]):
            raise ValueError("Unexpected V7 training provenance")
        if ensemble["folds"] != [1, 2, 3, 4, 5] or ensemble["source"] != "training_only_oof":
            raise ValueError("Incomplete or non-OOF-selected ensemble")
        if ensemble["threshold"] != summary["selected_threshold"]:
            raise ValueError("OOF threshold changed")
        artifacts = [folder / name for name in ("config.json", "summary.json", "ensemble.json", "provenance.json", "oof_predictions.csv")]
        for fold in range(1, 6):
            artifacts.extend(folder / f"fold_{fold}" / name for name in
                ("model.pt", "preprocessing.joblib", "partitions.json", "calibration.json", "result.json"))
        hashes.update({p.relative_to(ROOT).as_posix(): sha256_file(p) for p in artifacts})
        settings[dataset] = {"run_dir": folder.relative_to(ROOT).as_posix(),
            "primary_threshold": ensemble["threshold"], "paper_threshold": paper[dataset]["paper_threshold"],
            "paper_reference": paper[dataset], "test_rows_expected": {"Protein": 310, "Peptide": 351, "Combined": 661}[dataset]}
    lock = {"created_at": timestamp(), "model_id": "V7_Full", "training_root": str(training_root),
        "inference": "mean of five temperature-calibrated fold probabilities", "datasets": settings,
        "file_hashes": hashes, "test_fitting_allowed": False,
        "historical_test_feedback": "V7 optimization considered prior V6 results on these same tests; this is a disclosed same-set re-evaluation, not a new blind validation."}
    write_frozen(output / "evaluation_lock.json", json_bytes(lock))
    return lock


def audit_scaler(scaler, fitting_values):
    values = np.asarray(fitting_values, dtype=np.float64)
    if int(scaler.n_samples_seen_) != len(values):
        raise ValueError("Scaler fitted row count differs from fitting partition")
    mean, variance = values.mean(0), values.var(0)
    if not np.allclose(scaler.mean_, mean, atol=1e-10, rtol=1e-10):
        raise ValueError("Scaler mean includes wrong rows")
    if not np.allclose(scaler.var_, variance, atol=1e-10, rtol=1e-10):
        raise ValueError("Scaler variance includes wrong rows")


def audit_training_preprocessing(dataset, folder, members):
    train = load_split(dataset)
    folds = load_folds(dataset, train)
    means, _ = load_residue_means(dataset)
    raw, _ = load_descriptors(dataset, train)
    cfg = read_json(folder / "config.json")
    audits = []
    for fold, (model, columns, temperature) in enumerate(members, start=1):
        subdir = folder / f"fold_{fold}"
        pre, parts = joblib.load(subdir / "preprocessing.joblib"), read_json(subdir / "partitions.json")
        fitting, stopping, calibration = inner_partitions(train, np.flatnonzero(folds.fold.to_numpy() != fold),
            dataset, cfg["training"]["seed"] + fold, **cfg["partitions"])
        validation = np.flatnonzero(folds.fold.to_numpy() == fold)
        for name, expected in (("fitting", fitting), ("stopping", stopping), ("calibration", calibration), ("outer_validation", validation)):
            if parts[name] != expected.tolist():
                raise ValueError("Recorded partitions differ from training protocol")
        if not np.array_equal(pre["fitting_rows"], fitting) or columns != list(range(432)):
            raise ValueError("Unexpected preprocessing fitting rows/descriptor columns")
        cal = read_json(subdir / "calibration.json")
        if cal["rows"] != calibration.tolist() or temperature != cal["temperature"] or not np.isfinite(temperature) or temperature <= 0:
            raise ValueError("Invalid internal calibration record")
        audit_scaler(pre["mean_scaler"], means[fitting])
        audit_scaler(pre["descriptor_scaler"], raw[fitting])
        for normalizer, scaler in ((model.mean_normalizer, pre["mean_scaler"]),
                                   (model.descriptor_normalizer, pre["descriptor_scaler"])):
            for key in ("mean", "scale"):
                expected = torch.tensor(getattr(scaler, key + "_"), dtype=torch.float32)
                if not torch.equal(getattr(normalizer, key).cpu(), expected):
                    raise ValueError("Checkpoint normalization differs from saved training preprocessing")
            if not normalizer.fitted.item():
                raise ValueError("Unfitted checkpoint normalization")
        audits.append({"fold": fold, "n_fitting": len(fitting), "n_stopping": len(stopping),
            "n_calibration": len(calibration), "n_outer_validation": len(validation),
            "temperature": temperature, "training_only_normalization_verified": True})
    return audits


class OriginalTestDataset:
    def __init__(self, dataset):
        self.frame = load_split(dataset, "test")
        source = ROOT.parent / "BiToxNet/Dataset" / dataset / "test.csv"
        snapshot = ROOT / "data/raw" / dataset / "test.csv"
        if sha256_file(source) != sha256_file(snapshot):
            raise ValueError("Test snapshot differs from the original source CSV")
        index_path = cache_root() / "indices" / f"{dataset}_test.json"
        index = read_json(index_path)
        if index["dataset"] != dataset or index["split"] != "test" or not index["complete"]:
            raise ValueError("Complete matching test-residue index required")
        if index["raw_test_sha256"] != sha256_file(snapshot) or index["embedding_config_sha256"] != sha256_file(EMBEDDING_CONFIG):
            raise ValueError("Test-residue input/configuration mismatch")
        if index["sequence_order_sha256"] != sequence_order_hash(self.frame.Sequence.tolist()) or len(index["rows"]) != len(self.frame):
            raise ValueError("Test-residue sequence order mismatch")
        train = load_split(dataset)
        if set(train.Sequence) & set(self.frame.Sequence):
            raise ValueError("Exact training/test overlap")
        self.arrays = []
        for row, sequence in enumerate(self.frame.Sequence):
            values, meta = read_cached_residues(sequence)
            expected = {"row_index": row, "sequence_sha256": sequence_hash(sequence),
                        "length": len(sequence), "array_sha256": meta["array_sha256"]}
            if index["rows"][row] != expected:
                raise ValueError("Test cache mapping/hash mismatch")
            self.arrays.append(values)
        # Raw sequence-only descriptors. Each fold normalizes them internally.
        self.descriptors = np.stack([sequence_descriptors(s) for s in self.frame.Sequence])
        self.provenance = {"test_csv_sha256": sha256_file(snapshot), "index_sha256": sha256_file(index_path),
                           "rows": len(self.frame), "original_source_identical": True}

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index):
        row = self.frame.iloc[index]
        return {"residue_embeddings": self.arrays[index], "sequence": row.Sequence,
                "global_descriptors": self.descriptors[index], "row_index": index, "label": int(row.Label)}


@torch.inference_mode()
def predict_members(members, batches, device):
    if len(members) != 5:
        raise ValueError("All five members are required")
    records = []
    for batch in batches:
        inputs = move_inputs(batch, device)
        raw, calibrated = [], []
        for model, columns, temperature in members:
            model.eval()
            view = dict(inputs)
            view["global_descriptors"] = inputs["global_descriptors"][:, columns]
            logits = model(view)
            if not torch.isfinite(logits).all():
                raise ValueError("Nonfinite test logits")
            raw.append(torch.sigmoid(logits))
            calibrated.append(torch.sigmoid(logits / temperature))
        probabilities = torch.stack(calibrated).mean(0).cpu().numpy()
        raw_average = torch.stack(raw).mean(0).cpu().numpy()
        fold_p = torch.stack(calibrated, dim=1).cpu().numpy()
        for i, row in enumerate(batch["row_indices"].tolist()):
            records.append({"row_index": row, "label": int(batch["labels"][i]),
                "probability": float(probabilities[i]), "raw_ensemble_probability": float(raw_average[i]),
                **{f"fold_{fold+1}_probability": float(fold_p[i, fold]) for fold in range(5)}})
    return pd.DataFrame(records)


def metric_rows(dataset, paper, actual):
    return [{"dataset": dataset, "method": name, **{key: values[key] for key in METRICS}}
            for name, values in (("BiToxNet_paper", paper), ("V7_Full_measured", actual),
                ("V7_minus_paper", {key: actual[key] - paper[key] for key in METRICS}))]


def create_report(output, results, lock):
    records, thresholds = [], []
    lines = ["# V7 与 BiToxNet 原文：同一原独立测试集对比", "", f"完成时间：{timestamp()}", "",
        "原文数字为论文 Table 1 的报告值，V7 数字为本次实测。没有用训练集 CV/OOF 指标代替测试指标。",
        "V7 主结果使用已冻结的五折温度校准集成与训练 OOF 阈值；未重训、未在测试数据上拟合任何参数。", "",
        "## 主结果", "", "除 MCC 外均显示为百分数；差值为 V7 减原文，单位为百分点（MCC 为直接差）。", "",
        "| 数据集 | 方法 | Accuracy (%) | Sensitivity (%) | Specificity (%) | MCC | AUC (%) |",
        "|---|---|---:|---:|---:|---:|---:|"]
    for dataset in DATASETS:
        result = results[dataset]
        current = metric_rows(dataset, result["paper_reference"], result["metrics"])
        records.extend(current)
        for row, label in zip(current, ("BiToxNet 原文", "V7 实测", "差值")):
            formatted = [(f"{row[k]:+.4f}" if k == "mcc" else f"{100*row[k]:+.2f}") if label == "差值"
                else (f"{row[k]:.4f}" if k == "mcc" else f"{100*row[k]:.2f}") for k in METRICS]
            lines.append("| " + " | ".join([dataset, label, *formatted]) + " |")
        for name, threshold, metrics in (("OOF_selected_primary", result["threshold"], result["metrics"]),
            ("fixed_0.5_supplement", .5, result["fixed_05_metrics"]),
            ("paper_threshold_supplement", result["paper_reference"]["paper_threshold"], result["paper_threshold_metrics"])):
            thresholds.append({"dataset": dataset, "evaluation": name, "threshold": threshold, **{k: metrics[k] for k in METRICS}})
    pd.DataFrame(records).to_csv(output / "paper_comparison.csv", index=False)
    pd.DataFrame(thresholds).to_csv(output / "threshold_supplement.csv", index=False)
    lines += ["", "## 样本数、阈值与预测核验", "",
        "| 数据集 | 测试数（正/负） | V7 OOF 阈值 | 原文阈值 | 重载最大概率差 |",
        "|---|---|---:|---:|---:|"]
    for d in DATASETS:
        s = results[d]
        lines.append(f"| {d} | {s['metrics']['n_samples']}（{s['metrics']['n_pos']}/{s['metrics']['n_neg']}） | {s['threshold']:.3f} | {s['paper_reference']['paper_threshold']:.2f} | {s['reload_max_probability_difference']:.3e} |")
    lines += ["", "原文阈值来自论文第 13 页。为便于比较，以下另列使用原文阈值计算的 V7 结果。这是预先指定的补充分析，不根据测试优劣选阈值。", "",
        "| 数据集 | 阈值 | Accuracy (%) | Sensitivity (%) | Specificity (%) | MCC | AUC (%) |",
        "|---|---:|---:|---:|---:|---:|---:|"]
    for d in DATASETS:
        r = results[d]
        m = r["paper_threshold_metrics"]
        lines.append(f"| {d} | {r['paper_reference']['paper_threshold']:.2f} | {100*m['accuracy']:.2f} | {100*m['sensitivity']:.2f} | {100*m['specificity']:.2f} | {m['mcc']:.4f} | {100*m['auc']:.2f} |")
    lines += ["", "## 方法与解释边界", "",
        "- 测试 CSV 与 BiToxNet/Dataset 中对应原始文件按字节核对一致；行顺序、类别计数与冻结 ESM2 测试缓存逐条核验。",
        "- 每折模型使用各自的训练拟合子集 StandardScaler 和校准子集温度。已根据训练数据重新计算均值/方差，核对预处理未使用保留子集或测试数据。",
        "- 每条测试序列分别得到五个校准概率，最终取算术平均。全部检查点、温度和阈值在预测前保存哈希锁定；未按测试表现选择某一折。",
        "- 独立重建全部模型后复算预测，保存逐样本五折概率、最终概率和分类标签。",
        "- 原文行是作者报告值，本次没有重新训练 BiToxNet；V7 是五折集成，与作者训练方案不同。相同测试数据不意味着训练过程完全相同。",
        "- V7 的结构设计参考了此前 V6 在这些测试集上的结果。本轮评估未用测试标签调参，但整个研究历史已有测试反馈，不能宣称这是一份新的完全盲测结果。",
        "- Combined 是 Protein 与 Peptide 测试样本的并集，三行不能当作三个相互独立的外部证据。",
        "- 论文报告值已四舍五入；仅有该次训练种子，差值不代表统计显著性。若继续据此优化，应另用新的外部测试集确认泛化。", "",
        "原文来源：BiToxNet_Wang_et_al_2026_BMC_Biology.pdf，第 4 页 Table 1、第 13 页阈值定义。",
        "训练目录：" + lock["training_root"], "",
        "## 交付文件", "", "- paper_comparison.csv：五项主指标与原文差值。",
        "- threshold_supplement.csv：OOF、0.5、原文阈值三种预设口径。",
        "- <Dataset>/test_predictions.csv：逐条预测及五折校准概率。",
        "- <Dataset>/test_result.json：指标、混淆矩阵、来源和核验。",
        "- evaluation_lock.json、verification.json：预测前锁定与最终验收。",
        "- test_roc.png：三个数据集的 V7 ROC 曲线。"]
    (output / "V7_PAPER_TEST_COMPARISON.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), constrained_layout=True)
    for ax, d in zip(axes, DATASETS):
        table = pd.read_csv(output / d / "test_predictions.csv")
        fpr, tpr, _ = roc_curve(table.label, table.probability)
        ax.plot(fpr, tpr, lw=2, label=f"V7 AUC={results[d]['metrics']['auc']:.4f}")
        ax.plot([0, 1], [0, 1], "--", color="gray", lw=1)
        ax.set(title=f"{d} / original test (n={len(table)})", xlabel="False positive rate", ylabel="True positive rate", xlim=(0, 1), ylim=(0, 1.02))
        ax.legend(loc="lower right", fontsize=9)
        ax.grid(alpha=.2)
    fig.savefig(output / "test_roc.png", dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    training_root, output = args.training_root.resolve(), args.output.resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Preserve prior test evaluations; use an empty directory")
    output.mkdir(parents=True, exist_ok=True)
    lock = freeze_evaluation(training_root, output)
    device = torch.device(args.device)
    set_global_seed(42, deterministic=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    write_json(output / "environment.json", collect_environment_snapshot(device))
    results = {}
    for dataset in DATASETS:
        print(f"{timestamp()} Verify training-only preprocessing: {dataset}", flush=True)
        verify_hashes(ROOT, lock["file_hashes"])
        folder = training_root / dataset
        members, threshold = load_lean_ensemble(folder, str(device))
        if threshold != lock["datasets"][dataset]["primary_threshold"]:
            raise ValueError("Frozen threshold mismatch")
        audits = audit_training_preprocessing(dataset, folder, members)
        print(f"{timestamp()} Predict original independent test: {dataset}", flush=True)
        view = OriginalTestDataset(dataset)
        if len(view) != lock["datasets"][dataset]["test_rows_expected"]:
            raise ValueError("Unexpected independent-test sample count")
        batches = full_loader(view, np.arange(len(view)), 16)
        predictions = predict_members(members, batches, device)
        if predictions.row_index.tolist() != list(range(len(view))) or predictions.label.tolist() != view.frame.Label.tolist():
            raise ValueError("Test row/label alignment mismatch")
        predictions["seq_sha256"] = [sequence_hash(s) for s in view.frame.Sequence]
        predictions["predicted_label"] = (predictions.probability > threshold).astype(int)
        subdir = output / dataset
        subdir.mkdir()
        predictions.to_csv(subdir / "test_predictions.csv", index=False)
        # Rebuild five checkpoint objects; compare against the saved CSV.
        replay_members, _ = load_lean_ensemble(folder, str(device))
        replay = predict_members(replay_members, batches, device)
        saved = pd.read_csv(subdir / "test_predictions.csv")
        probability_columns = ["probability", "raw_ensemble_probability", *[f"fold_{f}_probability" for f in range(1, 6)]]
        difference = float(np.abs(replay[probability_columns].to_numpy() - saved[probability_columns].to_numpy()).max())
        if difference > 1e-6:
            raise ValueError("Ensemble checkpoint replay differs")
        y, p = saved.label.to_numpy(), saved.probability.to_numpy()
        paper = lock["datasets"][dataset]["paper_reference"]
        metrics = compute_binary_metrics(y, p, threshold)
        result = {"created_at": timestamp(), "dataset": dataset, "model_id": "V7_Full",
            "evaluation": "original_independent_test", "threshold": threshold, "metrics": metrics,
            "fixed_05_metrics": compute_binary_metrics(y, p, .5),
            "paper_threshold_metrics": compute_binary_metrics(y, p, paper["paper_threshold"]),
            "paper_reference": paper, "difference_v7_minus_paper": {k: metrics[k] - paper[k] for k in METRICS},
            "maximum_test_rows": len(view), "test_provenance": view.provenance,
            "reload_max_probability_difference": difference, "preprocessing_audits": audits,
            "test_used_for_this_run_selection": False, "historical_test_feedback_disclosed": True,
            "evaluation_lock_sha256": sha256_file(output / "evaluation_lock.json")}
        write_json(subdir / "test_result.json", result)
        results[dataset] = result
        print(f"{timestamp()} COMPLETED {dataset}: {metrics}", flush=True)
        del members, replay_members, view, batches
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    verify_hashes(ROOT, lock["file_hashes"])
    create_report(output, results, lock)
    write_json(output / "verification.json", {"created_at": timestamp(), "status": "PASSED",
        "models_verified": 15, "original_test_rows": {d: results[d]["metrics"]["n_samples"] for d in DATASETS},
        "no_training_or_test_fitting": True, "historical_test_feedback_disclosed": True,
        "maximum_probability_replay_difference": max(r["reload_max_probability_difference"] for r in results.values()),
        "evaluation_lock_sha256": sha256_file(output / "evaluation_lock.json"),
        "primary_thresholds": {d: results[d]["threshold"] for d in DATASETS},
        "all_five_metrics_above_paper": {d: all(results[d]["difference_v7_minus_paper"][k] > 0 for k in METRICS) for d in DATASETS}})
    print(f"{timestamp()} ALL ORIGINAL-TEST EVALUATIONS PASSED: {output}", flush=True)


if __name__ == "__main__":
    main()
