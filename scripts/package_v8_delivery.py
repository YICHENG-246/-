"""Package completed V8 results and all 15 Full fold checkpoints."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pipeline-root", type=Path, required=True)
    args = parser.parse_args()
    pipeline = args.pipeline_root.resolve()
    status = json.loads((pipeline / "status.json").read_text(encoding="utf-8"))
    evaluation = pipeline / "original_test"
    verification = json.loads((evaluation / "verification.json").read_text(encoding="utf-8"))
    if status["status"] != "completed" or len(status["completed"]) != 12 or verification["status"] != "PASSED":
        raise ValueError("Complete all CV jobs and original-test verification before packaging")
    files = []
    for p in evaluation.rglob("*"):
        if p.is_file():
            files.append((p, "evaluation/" + p.relative_to(evaluation).as_posix()))
    for variant in ("V8_A0", "V8_A1", "V8_A2", "V8_Full"):
        for p in (pipeline / variant).rglob("*"):
            if p.is_file() and (variant == "V8_Full" or p.suffix != ".pt"):
                files.append((p, "experiments/" + variant + "/" + p.relative_to(pipeline / variant).as_posix()))
    for p in pipeline.glob("*"):
        if p.is_file():
            files.append((p, "metadata/" + p.name))
    preserved = pipeline / "preserved_native_failure"
    if preserved.exists():
        files.extend((p, "metadata/preserved_native_failure/" + p.relative_to(preserved).as_posix())
                     for p in preserved.rglob("*") if p.is_file())
    for directory, suffix in (("src", ".py"), ("configs", ".json")):
        files.extend((p, "source/NeuroHiera/" + p.relative_to(ROOT).as_posix()) for p in (ROOT / directory).glob("*" + suffix))
    for relative in ("scripts/v8.py", "scripts/extract_v8_embeddings.py", "scripts/run_v8_pipeline.py",
        "scripts/v8_final_evaluation.py", "scripts/v7_final_evaluation.py", "scripts/package_v8_delivery.py", "scripts/resume_v8_pipeline.py",
        "scripts/v8_feature_diagnostics.py",
        "tests/test_v8_model.py", "docs/V8_IMPLEMENTATION.md", "docs/V8_OPTIMIZATION_PROPOSAL.md",
        "artifacts/v8_tests.txt", "artifacts/protocol_lock.json"):
        files.append((ROOT / relative, "source/NeuroHiera/" + relative))
    configuration = json.loads((ROOT / "configs/v8_embedding.json").read_text(encoding="utf-8"))
    feature_root = ROOT / "cache" / configuration["cache_version"]
    files.append((feature_root / "extraction_lock.json", "metadata/features/extraction_lock.json"))
    files.extend((p, "metadata/features/indices/" + p.name) for p in (feature_root / "indices").glob("*.json"))
    manifest = {"model": "ProtoMILNeuroNet V8_Full", "completed_cv_folds": 60,
        "exported_full_checkpoints": 15, "historical_test_feedback_disclosed": True,
        "files": {name: {"bytes": p.stat().st_size, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
                  for p, name in files}}
    target = pipeline / "NeuroHiera_V8_Results.zip"
    with ZipFile(target, "x", compression=ZIP_DEFLATED) as archive:
        for path, name in files:
            archive.write(path, name)
        archive.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2))
        archive.writestr("README.txt", "V8 results and reproduction overlay\n\nStart with evaluation/V8_PAPER_TEST_COMPARISON.md.\n"
            "Contains all 12 CV job summaries/OOF predictions, 15 Full checkpoints, original-test predictions, code and verification.\n"
            "Ablation checkpoints remain in the original local run directories and are not duplicated here.\n"
            "Raw data, ESM2 weights and large residue feature arrays are not included.\n"
            "This is disclosed same-set re-evaluation after historical V6/V7 test feedback, not a new blind test.\n")
    with ZipFile(target) as archive:
        if archive.testzip() is not None:
            raise ValueError("Archive CRC verification failed")
    report_copy = ROOT / "docs/V8_FINAL_TEST_REPORT.md"
    if report_copy.exists():
        raise FileExistsError("Preserve existing V8 report")
    shutil.copy2(evaluation / "V8_PAPER_TEST_COMPARISON.md", report_copy)
    shutil.copy2(evaluation / "paper_v7_v8_comparison.csv", ROOT / "artifacts/v8_paper_independent_test_comparison.csv")
    print(json.dumps({"file": str(target), "bytes": target.stat().st_size, "members": len(files) + 2}, ensure_ascii=False))


if __name__ == "__main__":
    main()
