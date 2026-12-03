"""Registered V6 CV verification, full-train refit and original held-out evaluation.

Run only after train.py --dataset ALL --model V6_routed --fivefold.
No decisions in this script depend on held-out predictions or metrics.
"""

import argparse
import gc
import math
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("HF_HOME", str(ROOT.parent / ".hf_cache"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "cache" / "matplotlib"))

import joblib
import numpy as np
import pandas as pd
import torch

from src.data import load_split
from src.descriptors import load_descriptors, sequence_descriptors, SCHEMA_PATH
from src.engine import compute_binary_metrics, set_global_seed, collect_environment_snapshot
from src.features import (embedding_config, cache_root, read_cached_residues,
                          window_spans, merge_windows, EMBEDDING_CONFIG)
from src.full_engine import (load_full_config, verify_full_run, fit_descriptor_scaler,
                             DescribedDataset, full_loader)
from src.local_data import LocalTrainingDataset
from src.local_engine import train_local_epoch, move_inputs
from src.models import build_model, count_parameters
from src.utils import (read_json, write_json, write_frozen, json_bytes, sha256_file,
                       sequence_hash, sequence_order_hash, timestamp, load_protocol)

DATASETS = ("Protein", "Peptide", "Combined")
METRICS = ("accuracy", "sensitivity", "specificity", "mcc", "auc")
PLAN = ROOT / "artifacts" / "v6_final_plan.json"
LOCK = ROOT / "artifacts" / "v6_test_lock.json"
WEIGHTS_LOCK = ROOT / "artifacts" / "v6_final_weights_lock.json"
FINAL_ROOT = ROOT / "runs" / "final" / "V6_routed_seed42"


def select_refit_epochs(fold_metrics):
    """Use all five validation-selected epochs, never the best-scoring fold."""
    if sorted(fold_metrics.fold.tolist()) != [1, 2, 3, 4, 5]:
        raise ValueError("Require exactly the five registered folds")
    values = fold_metrics.best_epoch.to_numpy(dtype=np.float64)
    if not np.isfinite(values).all() or (values != values.astype(int)).any() or (values < 1).any() or (values > 100).any():
        raise ValueError("Invalid CV-selected epochs")
    return int(np.median(values))


def check_hashes(root, hashes):
    for relative, expected in hashes.items():
        if sha256_file(Path(root) / relative) != expected:
            raise ValueError(f"Locked implementation/input changed: {relative}")


def assert_lock():
    lock = read_json(LOCK)
    check_hashes(ROOT, lock["file_hashes"])
    if lock["threshold"] != .5 or lock["seed"] != 42 or lock["model_id"] != "V6_routed":
        raise ValueError("Unexpected final-test lock")
    return lock


def lock_after_cv(device):
    plan = read_json(PLAN)
    check_hashes(ROOT, plan["source_hashes"])
    if load_full_config("V6_routed") != plan["architecture_and_training_config"]:
        raise ValueError("V6 configuration differs from the preregistration")
    records = {}
    file_hashes = dict(plan["source_hashes"])
    checks = read_json(ROOT / "artifacts" / "v6_final_implementation_checks.json")
    if checks["status"] != "PASSED" or checks["test_module_sha256"] != sha256_file(ROOT / "tests" / "test_v6_final_protocol.py"):
        raise ValueError("Final protocol checks must pass for the current implementation")
    if checks["evaluator_sha256"] != sha256_file(__file__):
        raise ValueError("Final evaluator changed after its checks were recorded")
    for path in (PLAN, Path(__file__), ROOT / "configs" / "baseline.json",
                 ROOT / "tests" / "test_v6_final_protocol.py",
                 ROOT / "artifacts" / "v6_final_implementation_checks.json"):
        file_hashes[path.relative_to(ROOT).as_posix()] = sha256_file(path)
    for dataset in DATASETS:
        folder = ROOT / "runs" / f"{dataset}_V6_routed_seed42"
        cfg = read_json(folder / "config.json")
        if cfg["runtime"] != {"mode": "fivefold", "folds": [1, 2, 3, 4, 5], "max_epochs": 100}:
            raise ValueError("Final training requires the complete registered CV")
        if cfg["model_params"] != plan["architecture_and_training_config"]["model_params"] or cfg["training"] != plan["architecture_and_training_config"]["training"]:
            raise ValueError("CV configuration mismatch")
        verify_full_run(folder, str(device))
        table = pd.read_csv(folder / "fold_metrics.csv")
        epochs = select_refit_epochs(table)
        for path in [folder / "config.json", folder / "fold_metrics.csv", folder / "oof_predictions.csv",
                     *[folder / f"fold_{fold}" / "model.pt" for fold in range(1, 6)]]:
            file_hashes[path.relative_to(ROOT).as_posix()] = sha256_file(path)
        records[dataset] = {"epochs": epochs, "cv_best_epochs": table.best_epoch.astype(int).tolist(),
                            "cv_run_dir": folder.relative_to(ROOT).as_posix()}
    lock = {"model_id": "V6_routed", "seed": 42, "threshold": .5,
            "selection_rule": "integer median of five CV best epochs; fresh initialization on all train rows",
            "datasets": records, "file_hashes": file_hashes,
            "test_feedback_used_for_selection": False,
            "paper_reference": read_json(ROOT / "configs" / "baseline.json")["evaluation_protocol"]["paper_table1_reference"]}
    # No changing timestamp in an immutable record: rerunning must match exactly.
    write_frozen(LOCK, json_bytes(lock))
    print(f"Final protocol locked before test extraction: {records}", flush=True)
    return lock


def model_folder(dataset):
    return FINAL_ROOT / dataset


def refit_all(device):
    lock = assert_lock()
    for dataset in DATASETS:
        folder = model_folder(dataset)
        complete = folder / "training_complete.json"
        if complete.exists():
            saved = read_json(complete)
            if saved["test_lock_sha256"] != sha256_file(LOCK):
                raise ValueError("A saved refit belongs to another lock")
            check_hashes(folder, saved["file_hashes"])
            print(f"Reuse verified fixed refit: {dataset}", flush=True)
            continue
        folder.mkdir(parents=True, exist_ok=True)
        cfg = load_full_config("V6_routed")
        t = cfg["training"]
        epochs = lock["datasets"][dataset]["epochs"]
        residues = LocalTrainingDataset(dataset)
        raw, provenance = load_descriptors(dataset, residues.frame)
        indices = np.arange(len(residues))
        scaler = fit_descriptor_scaler(raw, indices)
        joblib.dump(scaler, folder / "descriptor_scaler.joblib")
        scaled = scaler.transform(raw.astype(np.float64)).astype(np.float32)
        view = DescribedDataset(residues, scaled)
        set_global_seed(lock["seed"], deterministic=True)
        torch.backends.cuda.matmul.allow_tf32 = False
        model = build_model(cfg).to(device)
        loader = full_loader(view, indices, t["micro_batch_size"], True, lock["seed"])
        optimizer = torch.optim.AdamW(model.parameters(), lr=t["learning_rate"], weight_decay=t["weight_decay"])
        history = []
        started = time.monotonic()
        print(f"Refit {dataset}: all {len(indices)} train rows, exactly {epochs} epochs, seed=42", flush=True)
        for epoch in range(1, epochs + 1):
            loss = train_local_epoch(model, loader, optimizer, device,
                                     t["effective_batch_size"], t["micro_batch_size"])
            history.append({"epoch": epoch, "train_loss": loss})
            pd.DataFrame(history).to_csv(folder / "history.csv", index=False)
            print(f"  {dataset} final epoch={epoch}/{epochs}, loss={loss:.5f}, elapsed={time.monotonic()-started:.1f}s", flush=True)
        checkpoint = {"config": cfg, "dataset": dataset, "epochs": epochs, "seed": 42,
                      "test_lock_sha256": sha256_file(LOCK),
                      "model_state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
        torch.save(checkpoint, folder / "model.pt")
        write_json(folder / "config.json", cfg)
        write_json(folder / "environment.json", collect_environment_snapshot(device))
        write_json(folder / "preprocessing.json", {
            "dataset": dataset, "fit_scope": "all_training_rows_only", "n_fitted": len(indices),
            "training_row_indices": indices.tolist(), "training_descriptor_provenance": provenance,
            "train_csv_sha256": sha256_file(ROOT / "data" / "raw" / dataset / "train.csv"),
            "descriptor_schema_sha256": sha256_file(SCHEMA_PATH),
            "independent_test_loaded_during_refit": False})
        write_json(complete, {"created_at": timestamp(), "dataset": dataset, "epochs": epochs,
                             "seed": 42, "trainable_parameters": count_parameters(model)[1],
                             "test_lock_sha256": sha256_file(LOCK), "independent_test_loaded": False,
                             "file_hashes": {name: sha256_file(folder / name) for name in
                                             ("model.pt", "descriptor_scaler.joblib", "config.json", "preprocessing.json", "history.csv")}})
        del model, optimizer, loader, view, residues, raw, scaled
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()


def assert_refits_complete():
    lock = assert_lock()
    file_hashes = {}
    for dataset in DATASETS:
        folder = model_folder(dataset)
        status = read_json(folder / "training_complete.json")
        check_hashes(folder, status["file_hashes"])
        if status["test_lock_sha256"] != sha256_file(LOCK) or status["epochs"] != lock["datasets"][dataset]["epochs"] or status["independent_test_loaded"]:
            raise ValueError("Invalid frozen full-training model")
        for name in (*status["file_hashes"], "training_complete.json"):
            path = folder / name
            file_hashes[path.relative_to(ROOT).as_posix()] = sha256_file(path)
    write_frozen(WEIGHTS_LOCK, json_bytes({"test_lock_sha256": sha256_file(LOCK),
                                         "file_hashes": file_hashes,
                                         "scope": "All three final models frozen before test extraction/prediction"}))
    return lock


def extract_test_residues(device):
    """Explicitly authorized test-only extraction after all model decisions/refits."""
    assert_refits_complete()
    from transformers import AutoTokenizer, EsmModel
    cfg = embedding_config()
    directory = (ROOT / cfg["model_path"]).resolve()
    if sha256_file(directory / "model.safetensors") != cfg["weights_sha256"]:
        raise ValueError("ESM weights mismatch")
    training_extraction = read_json(cache_root() / "extraction_lock.json")
    model_file_hashes = {p.name: sha256_file(p) for p in sorted(directory.iterdir()) if p.is_file()}
    if training_extraction != {"embedding_config_sha256": sha256_file(EMBEDDING_CONFIG),
                                "model_file_hashes": model_file_hashes, "torch": str(torch.__version__)}:
        raise ValueError("Test extraction must exactly match the training feature definition")
    set_global_seed(42, deterministic=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    tokenizer = AutoTokenizer.from_pretrained(str(directory), local_files_only=True)
    model = EsmModel.from_pretrained(str(directory), local_files_only=True, add_pooling_layer=False).float().to(device).eval()
    model.requires_grad_(False)
    for dataset in DATASETS:
        started = time.monotonic()
        frame = load_split(dataset, "test")
        entries, extracted, reused = [], 0, 0
        for row, sequence in enumerate(frame.Sequence):
            key = sequence_hash(sequence)
            folder = cache_root() / "residues"
            array_path, meta_path = folder / f"{key}.npy", folder / f"{key}.json"
            if array_path.exists() and meta_path.exists():
                _, meta = read_cached_residues(sequence, cfg)
                reused += 1
            else:
                spans, arrays = window_spans(len(sequence), cfg["window_size"], cfg["stride"]), []
                for start, end in spans:
                    tokens = tokenizer(sequence[start:end], return_tensors="pt", return_special_tokens_mask=True)
                    special = tokens.pop("special_tokens_mask")[0].bool()
                    valid = (tokens["attention_mask"][0] == 1) & ~special
                    with torch.inference_mode():
                        hidden = model(**{k: v.to(device) for k, v in tokens.items()}).last_hidden_state
                    values = hidden[0, valid.to(device)].float().cpu().numpy()
                    if len(values) != end - start:
                        raise ValueError("Test token/residue alignment mismatch")
                    arrays.append(values)
                values = merge_windows(len(sequence), spans, arrays, cfg["hidden_size"])
                temporary = array_path.with_suffix(".partial")
                with temporary.open("wb") as stream:
                    np.save(stream, values, allow_pickle=False)
                temporary.replace(array_path)
                meta = {"sequence_sha256": key, "length": len(sequence), "windows": [list(x) for x in spans],
                        "array_sha256": sha256_file(array_path), "embedding_config_sha256": sha256_file(EMBEDDING_CONFIG),
                        "weights_sha256": cfg["weights_sha256"]}
                write_json(meta_path, meta)
                extracted += 1
            entries.append({"row_index": row, "sequence_sha256": key, "length": len(sequence), "array_sha256": meta["array_sha256"]})
            if row == 0 or (row + 1) % 25 == 0 or row + 1 == len(frame):
                print(f"Test ESM {dataset}: {row+1}/{len(frame)}, new={extracted}, reused={reused}, elapsed={time.monotonic()-started:.1f}s", flush=True)
        index = {"dataset": dataset, "split": "test", "complete": True,
                 "embedding_config_sha256": sha256_file(EMBEDDING_CONFIG),
                 "raw_test_sha256": sha256_file(ROOT / "data" / "raw" / dataset / "test.csv"),
                 "sequence_order_sha256": sequence_order_hash(frame.Sequence.tolist()), "rows": entries}
        write_frozen(cache_root() / "indices" / f"{dataset}_test.json", json_bytes(index))
        write_json(ROOT / "artifacts" / f"v6_test_embedding_{dataset}.json", {
            "created_at": timestamp(), "rows": len(frame), "extracted": extracted, "reused": reused,
            "test_lock_sha256": sha256_file(LOCK), "status": "PASSED"})
    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


class HeldOutDataset:
    def __init__(self, dataset, scaler):
        self.frame = load_split(dataset, "test")
        index = read_json(cache_root() / "indices" / f"{dataset}_test.json")
        if not index["complete"] or index["split"] != "test" or index["dataset"] != dataset:
            raise ValueError("A complete matching test feature index is required")
        if index["embedding_config_sha256"] != sha256_file(EMBEDDING_CONFIG) or index["raw_test_sha256"] != sha256_file(ROOT / "data" / "raw" / dataset / "test.csv"):
            raise ValueError("Test feature provenance mismatch")
        if index["sequence_order_sha256"] != sequence_order_hash(self.frame.Sequence.tolist()) or len(index["rows"]) != len(self.frame):
            raise ValueError("Test index order mismatch")
        self.arrays = []
        for row, sequence in enumerate(self.frame.Sequence):
            entry = index["rows"][row]
            values, meta = read_cached_residues(sequence)
            if entry != {"row_index": row, "sequence_sha256": sequence_hash(sequence), "length": len(sequence), "array_sha256": meta["array_sha256"]}:
                raise ValueError("Test cache row mapping mismatch")
            self.arrays.append(values)
        # Transform only. Never fit or select descriptors using test samples/labels.
        raw = np.stack([sequence_descriptors(s) for s in self.frame.Sequence])
        self.descriptors = scaler.transform(raw.astype(np.float64)).astype(np.float32)

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index):
        row = self.frame.iloc[index]
        return {"residue_embeddings": self.arrays[index], "label": int(row.Label),
                "row_index": int(index), "sequence": row.Sequence, "global_descriptors": self.descriptors[index]}


@torch.inference_mode()
def predict_routed(model, loader, device):
    model.eval()
    records = []
    for batch in loader:
        logits, aux = model(move_inputs(batch, device), return_aux=True)
        for row, label, probability, alpha, length in zip(
                batch["row_indices"].tolist(), batch["labels"].long().tolist(),
                torch.sigmoid(logits).cpu().double().tolist(), aux["fusion_gate"].flatten().cpu().double().tolist(),
                aux["lengths"].cpu().tolist()):
            records.append({"row_index": row, "label": label, "probability": probability,
                            "deep_gate_alpha": alpha, "length": length})
    return pd.DataFrame(records)


def evaluate_all(device):
    lock = assert_refits_complete()
    summaries = {}
    for dataset in DATASETS:
        folder = model_folder(dataset)
        scaler = joblib.load(folder / "descriptor_scaler.joblib")
        # Verify saved preprocessing is exactly the all-training fit.
        train = load_split(dataset)
        raw, _ = load_descriptors(dataset, train)
        expected = fit_descriptor_scaler(raw, np.arange(len(train)))
        if scaler.n_samples_seen_ != len(train) or not np.allclose(scaler.mean_, expected.mean_, atol=1e-12, rtol=0) or not np.allclose(scaler.var_, expected.var_, atol=1e-12, rtol=0):
            raise ValueError("Final preprocessing contains wrong rows")
        view = HeldOutDataset(dataset, scaler)
        if set(train.Sequence) & set(view.frame.Sequence):
            raise ValueError("Exact training/test overlap")
        checkpoint = torch.load(folder / "model.pt", map_location="cpu", weights_only=True)
        cfg = checkpoint["config"]
        model = build_model(cfg).to(device)
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        loader = full_loader(view, np.arange(len(view)), cfg["training"]["micro_batch_size"])
        predictions = predict_routed(model, loader, device)
        if predictions.row_index.tolist() != list(range(len(view))) or predictions.label.tolist() != view.frame.Label.tolist():
            raise ValueError("Test prediction row/label mapping mismatch")
        predictions["seq_sha256"] = [sequence_hash(s) for s in view.frame.Sequence]
        predictions["predicted_label"] = (predictions.probability > lock["threshold"]).astype(int)
        path = folder / "test_predictions.csv"
        if path.exists():
            previous = pd.read_csv(path)
            pd.testing.assert_frame_equal(predictions, previous, check_exact=False, atol=1e-6, rtol=0)
        else:
            predictions.to_csv(path, index=False)
        # An independently reconstructed checkpoint must reproduce saved scores.
        reloaded = build_model(cfg).to(device)
        reloaded.load_state_dict(torch.load(folder / "model.pt", map_location="cpu", weights_only=True)["model_state_dict"], strict=True)
        replay = predict_routed(reloaded, loader, device)
        saved = pd.read_csv(path)
        difference = float(np.abs(replay.probability.to_numpy() - saved.probability.to_numpy()).max())
        if difference > 1e-6:
            raise ValueError("Final held-out checkpoint replay differs")
        metrics = compute_binary_metrics(saved.label.to_numpy(), saved.probability.to_numpy(), lock["threshold"])
        if not np.array_equal(saved.predicted_label, (saved.probability > .5).astype(int)):
            raise ValueError("Prediction threshold mismatch")
        summary = {"created_at": timestamp(), "dataset": dataset, "model_id": "V6_routed",
                   "evaluation": "original_independent_test", "epochs": checkpoint["epochs"],
                   "seed": 42, "test_lock_sha256": sha256_file(LOCK), "metrics": metrics,
                   "paper_reference": lock["paper_reference"][dataset],
                   "difference_v6_minus_paper": {k: metrics[k] - lock["paper_reference"][dataset][k] for k in METRICS},
                   "deep_gate_alpha": {"mean": float(saved.deep_gate_alpha.mean()), "std": float(saved.deep_gate_alpha.std(ddof=0)),
                                       "min": float(saved.deep_gate_alpha.min()), "max": float(saved.deep_gate_alpha.max())},
                   "test_csv_sha256": sha256_file(ROOT / "data" / "raw" / dataset / "test.csv"),
                   "test_prediction_sha256": sha256_file(path), "model_sha256": sha256_file(folder / "model.pt"),
                   "maximum_replay_probability_difference": difference,
                   "preprocessing_training_only_verified": True, "test_used_for_selection": False}
        write_json(folder / "test_result.json", summary)
        summaries[dataset] = summary
        print(f"Original independent test completed: {dataset}, {metrics}", flush=True)
        del model, reloaded, loader, view, raw
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return summaries


def create_report(summaries):
    records = []
    lines = ["# V6与BiToxNet原文：相同原独立测试集评价", "", f"完成时间：{timestamp()}", "",
             "本报告比较原独立测试集上的五项指标。原文值来自Table 1，V6为本轮固定方案的实测值；没有使用CV值替代测试值。", "",
             "除MCC外显示为百分数；差值为V6减原文，百分数指标差值单位为百分点，MCC为直接差值。", "",
             "| 数据集 | 方法 | Accuracy (%) | Sensitivity (%) | Specificity (%) | MCC | AUC (%) |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for dataset in DATASETS:
        summary = summaries[dataset]
        for method, values in (("BiToxNet原文", summary["paper_reference"]), ("V6实测", summary["metrics"]),
                               ("差值", summary["difference_v6_minus_paper"])):
            records.append({"dataset": dataset, "method": method, **{k: values[k] for k in METRICS},
                            "evaluation": "original_independent_test"})
            formatted = [f"{values[k]:+.4f}" if k == "mcc" and method == "差值" else
                         f"{values[k]:.4f}" if k == "mcc" else
                         f"{100*values[k]:+.2f}" if method == "差值" else f"{100*values[k]:.2f}" for k in METRICS]
            lines.append("| " + " | ".join([dataset, method, *formatted]) + " |")
    pd.DataFrame(records).to_csv(ROOT / "artifacts" / "v6_paper_independent_test_comparison.csv", index=False)
    lock = read_json(LOCK)
    lines += ["", "## 模型与实验过程", "",
              "- V6：残基属性早融合、多尺度卷积、11维生化统计条件注意力、分层Transformer；晚融合只用实际长度路由T与独立归一化的ESM均值M；无生化向量直接晚注入，无类型残差头。",
              "- 按预登记方案，三个数据集各完成固定五折，最大100轮，验证AUC早停。没有追加种子或超参数搜索。",
              "- 完整训练集重训均从头初始化，seed=42；训练轮数仅由对应五折最佳轮数的中位数确定。测试之前冻结所有结构、配置和训练轮数。",
              "- 测试ESM使用与训练相同的冻结权重、float32、1000/750滑窗、重叠均值及特殊符号排除规则；Combined按自身行顺序复用同序列缓存。",
              "- 描述符scaler仅在训练样本拟合，测试仅transform；全训练行数和均值/方差已重新核验。",
              "- V6所有数据集阈值预先固定为严格p>0.50。原文Protein/Peptide/Combined分别为0.55/0.45/0.50；未使用测试调整阈值。",
              "- 每个测试检查点均独立重建并复算预测与指标，未按测试表现挑选检查点。", "",
              "| 数据集 | CV最佳轮次（五折） | 完整训练轮数 | 测试样本数 | 重载最大概率差 | 平均深度门控alpha |",
              "|---|---|---:|---:|---:|---:|"]
    for dataset in DATASETS:
        s, c = summaries[dataset], lock["datasets"][dataset]
        lines.append(f"| {dataset} | {c['cv_best_epochs']} | {c['epochs']} | {s['metrics']['n_samples']} | {s['maximum_replay_probability_difference']:.3e} | {s['deep_gate_alpha']['mean']:.4f} |")
    improved = {d: {k: summaries[d]["difference_v6_minus_paper"][k] > 0 for k in METRICS} for d in DATASETS}
    lines += ["", "## 结论与边界", "",
              "五项指标逐项是否高于论文报告值：", "", *[f"- {d}: {improved[d]}" for d in DATASETS], "",
              "单种子结果，尚无多种子稳定性或统计显著性证明；论文值经过四舍五入。Combined测试样本是Protein与Peptide测试样本的并集，不能视为三次独立外部验证。",
              "前期BiToxNet复现曾使用这些测试数据，本项目已在初始协议中披露；本轮V6没有以测试指标选择结构、参数、阈值或检查点。V6设计曾参考训练集内部开发验证，因此CV结果属于开发评价。",
              "测试集已用于本轮最终评价；之后若据此修改模型，需披露测试反馈，并用新的独立数据确认泛化。不能把后续修改继续宣称为本测试集完全未参与选择。", "",
              "## 文件", "",
              "- `artifacts/v6_final_plan.json`：正式实验前登记。",
              "- `artifacts/v6_test_lock.json`：测试前冻结版本与训练轮数。",
              "- `artifacts/v6_final_verification.json`：完整验收。",
              "- `artifacts/v6_paper_independent_test_comparison.csv`：五项测试指标及差值。",
              "- `runs/<Dataset>_V6_routed_seed42/`：五折权重、history、OOF和重载核验。",
              "- `runs/final/V6_routed_seed42/<Dataset>/`：完整训练模型、scaler、测试逐条预测和指标。",
              "- `artifacts/v6_final_learning_curves.png`、`artifacts/v6_final_test_roc.png`：训练轨迹与测试ROC。",
              "- `artifacts/v6_final_source/`：源码和配置快照。", "",
              "原文来源：本地`BiToxNet_Wang_et_al_2026_BMC_Biology.pdf`第4页Table 1、第13页阈值说明；DOI: https://doi.org/10.1186/s12915-026-02508-8 。"]
    (ROOT / "docs" / "V6_FINAL_TEST_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    create_figures(summaries)
    snapshot = ROOT / "artifacts" / "v6_final_source"
    source_paths = list(lock["file_hashes"])
    # Weights/predictions remain in their run directories; source snapshot is small.
    source_paths = [p for p in source_paths if not p.startswith("runs/")]
    source_paths += ["artifacts/v6_test_lock.json", "tests/test_v6_final_protocol.py"]
    for relative in source_paths:
        source, target = ROOT / relative, snapshot / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() and sha256_file(target) != sha256_file(source):
            raise ValueError("Preserve historical final source snapshot")
        if not target.exists():
            shutil.copy2(source, target)
    report = {"created_at": timestamp(), "status": "PASSED", "model_id": "V6_routed",
              "cv_folds_verified": 15, "full_training_models": 3, "independent_test_models_verified": 3,
              "model_selection_using_test": False, "threshold_selection_using_test": False,
              "improved_metrics_against_paper": improved,
              "all_five_metrics_improved_on_all_datasets": all(all(v.values()) for v in improved.values()),
              "maximum_probability_replay_difference": max(s["maximum_replay_probability_difference"] for s in summaries.values()),
              "test_lock_sha256": sha256_file(LOCK), "report_sha256": sha256_file(ROOT / "docs" / "V6_FINAL_TEST_REPORT.md"),
              "weights_lock_sha256": sha256_file(WEIGHTS_LOCK),
              "snapshot_hashes": {p: sha256_file(snapshot / p) for p in source_paths}, "test_results": summaries}
    write_json(ROOT / "artifacts" / "v6_final_verification.json", report)


def create_figures(summaries):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve
    fig, axes = plt.subplots(3, 2, figsize=(12, 10), constrained_layout=True)
    for i, dataset in enumerate(DATASETS):
        for fold in range(1, 6):
            h = pd.read_csv(ROOT / "runs" / f"{dataset}_V6_routed_seed42" / f"fold_{fold}" / "history.csv")
            axes[i, 0].plot(h.epoch, h.train_loss, label=f"Fold {fold}")
            axes[i, 1].plot(h.epoch, h.val_auc, label=f"Fold {fold}")
        for j, name in enumerate(("training BCE", "validation AUC")):
            axes[i, j].set(title=f"{dataset}: {name}", xlabel="Epoch", ylabel=name)
            axes[i, j].grid(alpha=.2)
        axes[i, 1].legend(fontsize=8)
    fig.savefig(ROOT / "artifacts" / "v6_final_learning_curves.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), constrained_layout=True)
    for ax, dataset in zip(axes, DATASETS):
        p = pd.read_csv(model_folder(dataset) / "test_predictions.csv")
        fpr, tpr, _ = roc_curve(p.label, p.probability)
        ax.plot(fpr, tpr, lw=2, label=f"V6 AUC={summaries[dataset]['metrics']['auc']:.4f}")
        ax.plot([0, 1], [0, 1], color="gray", ls="--", lw=1)
        ax.set(title=f"{dataset} original test", xlabel="False positive rate", ylabel="True positive rate", xlim=(0, 1), ylim=(0, 1.02))
        ax.legend(loc="lower right", fontsize=9)
        ax.grid(alpha=.2)
    fig.savefig(ROOT / "artifacts" / "v6_final_test_roc.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("all", "lock", "refit", "extract", "evaluate"), default="all")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    device = torch.device(args.device)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    if args.phase in ("all", "lock"):
        lock_after_cv(device)
    if args.phase in ("all", "refit"):
        refit_all(device)
    if args.phase in ("all", "extract"):
        extract_test_residues(device)
    if args.phase in ("all", "evaluate"):
        create_report(evaluate_all(device))


if __name__ == "__main__":
    main()
