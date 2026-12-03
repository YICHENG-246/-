"""Inspect current interpreter and run a synthetic CPU/GPU backward check."""

import importlib.metadata
import os
import platform
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils import PROJECT_ROOT, sha256_file, timestamp, write_json

os.environ.setdefault("HF_HOME", str(PROJECT_ROOT.parent / ".hf_cache"))
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

# Import torch first on this Windows environment, before scientific libraries.
import torch


def exercise_device(device):
    model = torch.nn.Linear(16, 1).to(device)
    x = torch.ones(8, 16, device=device)
    labels = torch.tensor([0., 1.] * 4, device=device).reshape(8, 1)
    loss = torch.nn.BCEWithLogitsLoss()(model(x), labels)
    loss.backward()
    if not torch.isfinite(loss) or not all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()):
        raise RuntimeError(f"Nonfinite loss or gradients: {device}")
    if device == "cuda":
        torch.cuda.synchronize()
    return {"forward_backward_passed": True, "synthetic_loss": float(loss.detach().cpu())}


def main():
    packages = {}
    for package in ("torch", "numpy", "pandas", "scikit-learn", "transformers", "safetensors", "joblib", "matplotlib"):
        packages[package] = importlib.metadata.version(package)
    report = {"created_at": timestamp(), "python": platform.python_version(), "executable": sys.executable, "platform": platform.platform(), "packages": packages, "cuda_available": torch.cuda.is_available(), "torch_cuda_runtime": torch.version.cuda, "cpu_check": exercise_device("cpu")}
    if report["cuda_available"]:
        props = torch.cuda.get_device_properties(0)
        report["gpu"] = {"name": props.name, "total_memory_bytes": props.total_memory, "device_count": torch.cuda.device_count(), **exercise_device("cuda")}
    weight_dir = PROJECT_ROOT.parent / ".hf_cache" / "esm2_local"
    weights = weight_dir / "model.safetensors"
    report["esm2_local"] = {"path": str(weight_dir), "weights_exist": weights.is_file(), "config_exists": (weight_dir / "config.json").is_file(), "weights_sha256": sha256_file(weights) if weights.is_file() else None}
    report["decision"] = "reuse_existing_environment" if report["cuda_available"] else "CPU is usable; investigate CUDA before residue extraction"
    report["status"] = "passed"
    write_json(PROJECT_ROOT / "artifacts" / "environment.json", report)
    installed = sorted(f"{d.metadata['Name']}=={d.version}" for d in importlib.metadata.distributions() if d.metadata.get("Name"))
    (PROJECT_ROOT / "artifacts" / "requirements.snapshot.txt").write_text("\n".join(installed) + "\n", encoding="utf-8")
    print(f"Python {report['python']}; torch {torch.__version__}; CUDA {report['torch_cuda_runtime']}; available={report['cuda_available']}", flush=True)
    if report["cuda_available"]:
        print(f"GPU: {report['gpu']['name']}; {report['gpu']['total_memory_bytes'] / 1024**3:.2f} GiB", flush=True)
    print("Synthetic forward/backward PASSED. Saved artifacts/environment.json", flush=True)


if __name__ == "__main__":
    main()
