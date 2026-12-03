"""Run stage-1 acceptance tests and save machine-readable evidence."""

import io
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils import PROJECT_ROOT, read_json, sha256_file, timestamp, write_json


def main():
    environment_path = PROJECT_ROOT / "artifacts" / "environment.json"
    audit_path = PROJECT_ROOT / "artifacts" / "data_audit.json"
    environment = read_json(environment_path)
    audit = read_json(audit_path)
    if environment["status"] != "passed" or audit["status"] != "passed":
        raise ValueError("Run environment check and data audit successfully first")
    if audit["protocol_lock_sha256"] != sha256_file(PROJECT_ROOT / "artifacts" / "protocol_lock.json"):
        raise ValueError("Audit is for a different protocol lock")
    suite = unittest.defaultTestLoader.discover(str(PROJECT_ROOT / "tests"), pattern="test_stage1.py")
    log = io.StringIO()
    result = unittest.TextTestRunner(stream=log, verbosity=2).run(suite)
    text = log.getvalue()
    print(text, end="", flush=True)
    (PROJECT_ROOT / "artifacts" / "stage1_tests.txt").write_text(text, encoding="utf-8")
    report = {"created_at": timestamp(), "status": "passed" if result.wasSuccessful() else "failed", "tests_run": result.testsRun, "failures": len(result.failures), "errors": len(result.errors), "skipped": len(result.skipped), "environment_sha256": sha256_file(environment_path), "data_audit_sha256": sha256_file(audit_path), "test_performance_computed": False, "source_hashes": {str(p.relative_to(PROJECT_ROOT).as_posix()): sha256_file(p) for folder in ("src", "scripts", "tests") for p in sorted((PROJECT_ROOT / folder).glob("*.py"))}}
    write_json(PROJECT_ROOT / "artifacts" / "stage1_verification.json", report)
    if not result.wasSuccessful():
        raise SystemExit(1)
    print("Stage 1 acceptance PASSED. See artifacts/stage1_verification.json", flush=True)


if __name__ == "__main__":
    main()
