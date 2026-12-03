"""Evaluate the pre-existing, unchanged B0 on the original three test sets."""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import joblib
import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from src.data import load_split
from src.engine import set_global_seed, train_one_epoch, predict_With_loss, compute_binary_metrics
from src.features import load_training_features, read_cached_residues, cache_root, EMBEDDING_CONFIG
from src.models import build_model, count_parameters
from src.utils import (read_json, write_json, write_frozen, json_bytes, sha256_file,
                       sequence_hash, sequence_order_hash, timestamp)
from scripts.verify_run import verify_run_directory
from scripts.v6_final_evaluation import select_refit_epochs, check_hashes

DATASETS = ("Protein", "Peptide", "Combined")
METRICS = ("accuracy", "sensitivity", "specificity", "mcc", "auc")
PLAN = ROOT / "artifacts" / "b0_final_plan.json"
LOCK = ROOT / "artifacts" / "b0_final_weights_lock.json"
FINAL = ROOT / "runs" / "final" / "B0_residue_mean_mlp_seed42"


def register_plan():
    """Register unchanged historical configs before any B0 held-out evaluation."""
    files = [*sorted((ROOT / "src").glob("*.py")), Path(__file__),
             ROOT / "scripts" / "verify_run.py", ROOT / "scripts" / "train.py",
             ROOT / "scripts" / "v6_final_evaluation.py", ROOT / "configs" / "baseline.json"]
    hashes = {p.relative_to(ROOT).as_posix(): sha256_file(p) for p in files}
    hashes.update(read_json(ROOT / "artifacts" / "protocol_lock.json")["file_hashes"])
    records = {}
    for dataset in DATASETS:
        folder = ROOT / "runs" / f"{dataset}_B0_residue_mean_mlp_seed42"
        cfg = read_json(folder / "config.json")
        if cfg["model_id"] != "B0_residue_mean_mlp" or cfg["feature_source"]["type"] != "residue_cache_mean":
            raise ValueError("Use the original residue-mean B0, not the legacy cached-mean variant")
        if cfg["training"]["threshold"] != .5 or cfg["training"]["seed"] != 42:
            raise ValueError("Preserve original B0 threshold and seed")
        table = pd.read_csv(folder / "fold_metrics.csv")
        records[dataset] = {"config": cfg, "cv_best_epochs": table.best_epoch.astype(int).tolist(),
                            "epochs": select_refit_epochs(table)}
        for path in [folder / "config.json", folder / "fold_metrics.csv", folder / "oof_predictions.csv",
                     folder / "provenance.json", *[folder / f"fold_{f}" / "model.pt" for f in range(1, 6)],
                     *[folder / f"fold_{f}" / "scaler.joblib" for f in range(1, 6)]]:
            hashes[path.relative_to(ROOT).as_posix()] = sha256_file(path)
    plan = {"model_id": "B0_residue_mean_mlp", "seed": 42, "threshold": .5,
            "purpose": "User-requested diagnostic test of the unchanged pre-existing B0, alongside original paper and V6",
            "registered_after_v6_test_disclosure": True, "b0_hyperparameters_changed": False,
            "test_used_to_select_b0_parameters_or_epochs": False,
            "refit_rule": "fresh seed42 initialization on all training rows; integer median of historical five-fold best epochs",
            "datasets": records, "file_hashes": hashes,
            "paper_reference": read_json(ROOT / "configs" / "baseline.json")["evaluation_protocol"]["paper_table1_reference"]}
    write_frozen(PLAN, json_bytes(plan))
    return plan


def test_means(dataset):
    """Same float64 residue mean -> float32 definition as historical B0 training."""
    frame = load_split(dataset, "test")
    index = read_json(cache_root() / "indices" / f"{dataset}_test.json")
    if index["split"] != "test" or not index["complete"] or index["dataset"] != dataset:
        raise ValueError("Require a matching complete test residue index")
    if index["raw_test_sha256"] != sha256_file(ROOT / "data" / "raw" / dataset / "test.csv") or index["embedding_config_sha256"] != sha256_file(EMBEDDING_CONFIG):
        raise ValueError("Test residue feature provenance differs")
    if index["sequence_order_sha256"] != sequence_order_hash(frame.Sequence.tolist()) or len(index["rows"]) != len(frame):
        raise ValueError("Test sequence order differs")
    means = []
    for row, sequence in enumerate(frame.Sequence):
        values, meta = read_cached_residues(sequence)
        expected = {"row_index": row, "sequence_sha256": sequence_hash(sequence), "length": len(sequence),
                    "array_sha256": meta["array_sha256"]}
        if index["rows"][row] != expected:
            raise ValueError("Test residue index row mapping differs")
        means.append(values.mean(axis=0, dtype=np.float64).astype(np.float32))
    return frame, np.stack(means)


def fit_all(plan, device):
    for dataset in DATASETS:
        folder = FINAL / dataset
        if (folder / "training_complete.json").exists():
            status = read_json(folder / "training_complete.json")
            if status["plan_sha256"] != sha256_file(PLAN):
                raise ValueError("Existing B0 refit belongs to another plan")
            check_hashes(folder, status["file_hashes"])
            continue
        folder.mkdir(parents=True, exist_ok=True)
        selected = plan["datasets"][dataset]
        cfg, epochs = selected["config"], selected["epochs"]
        frame, features, provenance = load_training_features(dataset, "B0_residue_mean_mlp")
        scaler = StandardScaler().fit(features.astype(np.float64))
        scaled = scaler.transform(features.astype(np.float64)).astype(np.float32)
        joblib.dump(scaler, folder / "scaler.joblib")
        set_global_seed(42, deterministic=True)
        torch.backends.cuda.matmul.allow_tf32 = False
        model = build_model(cfg).to(device)
        t = cfg["training"]
        loader = DataLoader(TensorDataset(torch.from_numpy(scaled), torch.tensor(frame.Label.to_numpy(), dtype=torch.float32)),
                            batch_size=t["batch_size"], shuffle=True, generator=torch.Generator().manual_seed(42),
                            num_workers=0, pin_memory=device.type == "cuda")
        optimizer = torch.optim.AdamW(model.parameters(), lr=t["learning_rate"], weight_decay=t["weight_decay"])
        history = []
        print(f"B0 full refit {dataset}: n={len(frame)}, epochs={epochs}, parameters={count_parameters(model)[1]}", flush=True)
        for epoch in range(1, epochs + 1):
            loss = train_one_epoch(model, loader, torch.nn.BCEWithLogitsLoss(), optimizer, device)
            history.append({"epoch": epoch, "train_loss": loss})
            print(f"  epoch={epoch}/{epochs}, loss={loss:.5f}", flush=True)
        pd.DataFrame(history).to_csv(folder / "history.csv", index=False)
        torch.save({"config": cfg, "epochs": epochs, "seed": 42, "dataset": dataset, "plan_sha256": sha256_file(PLAN),
                    "model_state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}, folder / "model.pt")
        write_json(folder / "preprocessing.json", {"fit_scope": "all_training_rows_only", "n_fitted": len(frame),
                                                   "training_provenance": provenance, "test_loaded_during_refit": False})
        write_json(folder / "training_complete.json", {"created_at": timestamp(), "plan_sha256": sha256_file(PLAN),
                   "file_hashes": {p: sha256_file(folder / p) for p in ("model.pt", "scaler.joblib", "history.csv", "preprocessing.json")}})
    hashes = {}
    for dataset in DATASETS:
        folder = FINAL / dataset
        status = read_json(folder / "training_complete.json")
        check_hashes(folder, status["file_hashes"])
        for name in (*status["file_hashes"], "training_complete.json"):
            p = folder / name
            hashes[p.relative_to(ROOT).as_posix()] = sha256_file(p)
    write_frozen(LOCK, json_bytes({"plan_sha256": sha256_file(PLAN), "file_hashes": hashes}))


def evaluate_all(plan, device):
    check_hashes(ROOT, plan["file_hashes"])
    check_hashes(ROOT, read_json(LOCK)["file_hashes"])
    results = {}
    for dataset in DATASETS:
        folder = FINAL / dataset
        train, means, _ = load_training_features(dataset, "B0_residue_mean_mlp")
        scaler = joblib.load(folder / "scaler.joblib")
        expected = StandardScaler().fit(means.astype(np.float64))
        if scaler.n_samples_seen_ != len(train) or not np.allclose(scaler.mean_, expected.mean_, atol=1e-12, rtol=0) or not np.allclose(scaler.var_, expected.var_, atol=1e-12, rtol=0):
            raise ValueError("B0 final scaler did not fit exactly all training samples")
        frame, means_test = test_means(dataset)
        if set(train.Sequence) & set(frame.Sequence):
            raise ValueError("Exact train/test sequence overlap")
        scaled = scaler.transform(means_test.astype(np.float64)).astype(np.float32)
        checkpoint = torch.load(folder / "model.pt", map_location="cpu", weights_only=True)
        model = build_model(checkpoint["config"]).to(device)
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        _, probabilities, _ = predict_With_loss(model, scaled, labels=None, batch_size=64, device=device)
        predictions = pd.DataFrame({"row_index": np.arange(len(frame)), "seq_sha256": [sequence_hash(s) for s in frame.Sequence],
                                    "label": frame.Label.to_numpy(), "probability": probabilities,
                                    "predicted_label": (probabilities > .5).astype(int)})
        path = folder / "test_predictions.csv"
        if path.exists():
            pd.testing.assert_frame_equal(predictions, pd.read_csv(path), check_exact=False, atol=1e-6, rtol=0)
        else:
            predictions.to_csv(path, index=False)
        reloaded = build_model(checkpoint["config"]).to(device)
        reloaded.load_state_dict(torch.load(folder / "model.pt", map_location="cpu", weights_only=True)["model_state_dict"], strict=True)
        _, replay, _ = predict_With_loss(reloaded, scaled, labels=None, batch_size=64, device=device)
        saved = pd.read_csv(path)
        difference = float(np.abs(replay - saved.probability.to_numpy()).max())
        if difference > 1e-6:
            raise ValueError("B0 final checkpoint replay differs")
        metrics = compute_binary_metrics(saved.label.to_numpy(), saved.probability.to_numpy(), .5)
        ranks = rankdata(saved.probability.to_numpy(), method="average")
        y = saved.label.to_numpy();n1=int((y==1).sum());n0=int((y==0).sum())
        auc = float((ranks[y==1].sum()-n1*(n1+1)/2)/(n1*n0))
        if abs(auc-metrics["auc"]) > 1e-12:
            raise ValueError("Independent rank AUC differs")
        result = {"created_at": timestamp(), "dataset": dataset, "model_id": "B0_residue_mean_mlp",
                  "evaluation": "original_independent_test", "seed": 42, "epochs": checkpoint["epochs"],
                  "metrics": metrics, "maximum_replay_probability_difference": difference,
                  "paper_reference": plan["paper_reference"][dataset],
                  "difference_b0_minus_paper": {k: metrics[k]-plan["paper_reference"][dataset][k] for k in METRICS},
                  "test_used_to_select_b0_parameters": False, "plan_registered_after_v6_test_disclosure": True,
                  "model_sha256": sha256_file(folder / "model.pt"), "test_prediction_sha256": sha256_file(path),
                  "scaler_training_only_verified": True, "rank_auc_independently_verified": True}
        write_json(folder / "test_result.json", result)
        results[dataset] = result
        print(f"B0 ORIGINAL TEST {dataset}: {metrics}", flush=True)
    return results


def write_report(plan, results):
    rows = []
    lines = ["# B0原独立测试与原文对照", "", f"日期：{timestamp()}", "",
             "B0为既有B0_residue_mean_mlp，未依据测试结果调参：冻结ESM残基均值→训练集StandardScaler→640/128/64/1 MLP，Dropout0.3。", "",
             "原文为主要对照，V6作为已有方案的辅助参照。以下均为相同原独立测试集，非CV。除MCC外，单位为%。", "",
             "| 数据集 | 模型 | Accuracy | Sensitivity | Specificity | MCC | AUC |", "|---|---|---:|---:|---:|---:|---:|"]
    for dataset in DATASETS:
        v6 = read_json(ROOT / "runs" / "final" / "V6_routed_seed42" / dataset / "test_result.json")
        for name, m in (("BiToxNet原文", plan["paper_reference"][dataset]), ("B0实测", results[dataset]["metrics"]), ("V6实测", v6["metrics"])):
            rows.append({"dataset": dataset, "model": name, "evaluation": "original_independent_test", **{k: m[k] for k in METRICS}})
            cells = [f"{m[k]:.4f}" if k == "mcc" else f"{100*m[k]:.2f}" for k in METRICS]
            lines.append("| " + " | ".join([dataset, name, *cells]) + " |")
    pd.DataFrame(rows).to_csv(ROOT / "artifacts" / "paper_b0_v6_independent_test_comparison.csv", index=False)
    lines += ["", "## B0相对原文的差值", "", "百分数指标单位为百分点；MCC为直接差值。", "",
              "| 数据集 | Accuracy | Sensitivity | Specificity | MCC | AUC |", "|---|---:|---:|---:|---:|---:|"]
    for dataset in DATASETS:
        delta = results[dataset]["difference_b0_minus_paper"]
        lines.append("| " + " | ".join([dataset, *[f"{delta[k]:+.4f}" if k=="mcc" else f"{100*delta[k]:+.2f}" for k in METRICS]]) + " |")
    lines += ["", "## 固定实验与解释边界", "",
              "- 复用原B0已完成的五折，仅重载核验，不重跑五折、不搜索种子或超参数。", 
              "- 最终重训seed=42，轮数取历史五折最佳轮次中位数；Protein=11、Peptide=6、Combined=11。所有模型和scaler在本轮测试前冻结。",
              "- 测试均值与B0训练均值严格使用同一规则：全有效残基float64均值，再转float32；scaler只拟合训练集。",
              "- B0/V6阈值均固定p>0.50；原文三个阈值为0.55/0.45/0.50；未为了对齐测试结果更改阈值。AUC由连续分数计算。",
              "- 本次B0实验计划是在已经看到V6测试结果后登记，但B0结构、参数和CV轮数在此之前已存在且保持不变。本实验是固定历史方案的追加诊断评价，不能说整个研究从未接触测试数据。",
              "- 不能依据这组测试结果继续挑选模型、超参数、阈值，然后仍将同一测试集称为完全未参与开发。后续改进继续依赖训练集内部验证，并披露已有测试反馈，增加新的独立确认。",
              "- 单种子结果；不同结构还改变了归一化、参数量与训练轮数，因此B0/V6差异不能单独证明某个模块导致过拟合。Combined测试包含前两套样本，并非第三个独立外部验证。", "",
              "## 文件", "", "- `artifacts/b0_final_plan.json`、`artifacts/b0_final_weights_lock.json`：固定方案及权重记录。",
              "- `artifacts/b0_final_verification.json`：15个历史CV检查点及3个最终测试模型验收。",
              "- `runs/final/B0_residue_mean_mlp_seed42/<Dataset>/`：模型、scaler、训练轨迹和测试逐条预测。",
              "- `artifacts/paper_b0_v6_independent_test_comparison.csv`：原文、B0、V6完整精度对照。"]
    report = ROOT / "docs" / "B0_FINAL_TEST_REPORT.md"
    report.write_text("\n".join(lines)+"\n", encoding="utf-8")
    snapshot = ROOT / "artifacts" / "b0_final_source"
    hashes = {}
    import shutil
    for relative in [p for p in plan["file_hashes"] if not p.startswith("runs/")] + ["artifacts/b0_final_plan.json", "artifacts/b0_final_weights_lock.json"]:
        source, target = ROOT / relative, snapshot / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() and sha256_file(target) != sha256_file(source):
            raise ValueError("Do not overwrite an older B0 source snapshot")
        if not target.exists():
            shutil.copy2(source, target)
        hashes[relative] = sha256_file(target)
    write_json(ROOT / "artifacts" / "b0_final_verification.json", {
        "created_at": timestamp(), "status": "PASSED", "historical_cv_folds_replayed": 15,
        "full_training_models": 3, "test_models_replayed": 3,
        "maximum_probability_replay_difference": max(r["maximum_replay_probability_difference"] for r in results.values()),
        "rank_auc_independently_verified": True, "test_driven_b0_hyperparameter_selection": False,
        "registered_after_v6_test_disclosure": True, "report_sha256": sha256_file(report),
        "source_snapshot_hashes": hashes, "test_results": results})


def main():
    plan = register_plan()
    check_hashes(ROOT, plan["file_hashes"])
    for dataset in DATASETS:
        verify_run_directory(ROOT / "runs" / f"{dataset}_B0_residue_mean_mlp_seed42", device_str="cuda")
    device = torch.device("cuda")
    fit_all(plan, device)
    write_report(plan, evaluate_all(plan, device))


if __name__ == "__main__":
    main()
