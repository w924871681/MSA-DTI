"""Audit the archived R119 UFCG / Rnd6 prospective evidence.

This is a read-only audit of the original records.  It does not regenerate any
deployment, does not open a target future, and does not treat the copied records as
new experimental results.

The R119 prefix seal hashes each `task_meta.json`; those files are not in the
closeout archive, so the per-model state hashes stored inside them are BLOCKED here.
The seal chain and the review/roster/calendar/task-clock chronology are checked.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import re
from datetime import datetime
from pathlib import Path


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def csv_rows(path: Path):
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def dt(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def result(status: str, **kw):
    return {"status": status, **kw}


def check_hash_chain(root: Path):
    r119 = root / "R119"
    seal_path = r119 / "outputs" / "prefix_seal.json"
    seal = load(seal_path)
    errors = []
    if sha256(r119 / "src" / "run119.py") != seal["script_sha"]:
        errors.append("run119.py does not match seal script_sha")
    if sha256(r119 / "protocol.md") != seal["protocol_sha"]:
        errors.append("protocol.md does not match seal protocol_sha")
    summary_sha = sha256(r119 / "outputs" / "summary119.json")
    seal_file_sha = sha256(seal_path)
    log = (r119 / "outputs" / "master.log").read_text(encoding="utf-8-sig")
    if f"R119 PREFIX SEALED: {seal['eligible_tasks']} {seal_file_sha}" not in log:
        errors.append("master.log does not record the same seal hash")
    if f"R119 EVALUATION COMPLETE: {summary_sha}" not in log:
        errors.append("master.log does not record the same summary hash")
    prep = load(r119 / "outputs" / "ufcg_prepare_receipt.json")
    roster = load(root / "R99" / "roster_receipt.json")
    if prep["archive_sha"] != roster["publisher_sha"]:
        errors.append("prepare archive_sha differs from roster publisher_sha")
    return result("PASS" if not errors else "FAIL", errors=errors, seal_sha256=seal_file_sha, summary_sha256=summary_sha,
                  script_sha256=sha256(r119 / "src" / "run119.py"), protocol_sha256=sha256(r119 / "protocol.md"))


def check_chronology(root: Path):
    r119 = root / "R119"
    seal = load(r119 / "outputs" / "prefix_seal.json")
    prep = load(r119 / "outputs" / "ufcg_prepare_receipt.json")
    roster = load(root / "R99" / "roster_receipt.json")
    calendar = load(root / "R99" / "calendar_receipt.json")
    clock = load(root / "R99" / "task_clock_seal.json")
    r64 = load(root / "P0" / "r64_decision_seal.json")
    r78 = load(root / "P0" / "r78_qualification_seal.json")
    seq = [
        ("r64_decision_seal", dt(r64["utc"])),
        ("r78_qualification_seal", dt(r78["recorded_utc"])),
        ("r99_roster", dt(roster["utc"])),
        ("r99_calendar", dt(calendar["utc"])),
        ("r99_task_clock", dt(clock["utc"])),
        ("r119_prepare", dt(prep["utc"])),
        ("r119_prefix_seal", dt(seal["utc"])),
    ]
    ordered = all(a[1] <= b[1] for a, b in zip(seq, seq[1:]))
    return result("PASS" if ordered else "FAIL", ordered=ordered, sequence=[(n, t.isoformat()) for n, t in seq])


def check_seal(root: Path):
    r119 = root / "R119"
    seal = load(r119 / "outputs" / "prefix_seal.json")
    tasks = seal["tasks"]
    ufcg = sum(1 for k in tasks if "/ufcg/" in k.replace("\\", "/"))
    rnd6 = sum(1 for k in tasks if "/rnd6/" in k.replace("\\", "/"))
    meta_only = all(k.endswith("task_meta.json") for k in tasks)
    no_future = all("future" not in k.lower() for k in tasks)
    state_hashes = "BLOCKED_MISSING_TASK_META: prefix_tasks/*/task_meta.json are not present; the seal only preserves their hashes"
    errors = []
    if seal.get("future_seen") is not False:
        errors.append("future_seen is not false")
    if seal.get("eligible_tasks") != 72 or len(tasks) != 72:
        errors.append("eligible task count is not 72")
    if (ufcg, rnd6) != (48, 24):
        errors.append(f"cohort counts {ufcg}/{rnd6}, expected 48/24")
    if not meta_only or not no_future:
        errors.append("seal manifest contains an unexpected path")
    return result("PASS" if not errors else "FAIL", errors=errors, future_seen=seal.get("future_seen"),
                  eligible_tasks=seal.get("eligible_tasks"), manifest_entries=len(tasks), ufcg_tasks=ufcg,
                  rnd6_tasks=rnd6, task_meta_only=meta_only, no_future_paths=no_future,
                  model_state_hashes=state_hashes)


def check_counts(root: Path):
    r119 = root / "R119"
    ufcg = csv_rows(r119 / "outputs" / "ufcg_cases.csv")
    rnd6 = csv_rows(r119 / "outputs" / "rnd6_cases.csv")
    dep = csv_rows(r119 / "outputs" / "external_deployments.csv.gz")
    fut = csv_rows(r119 / "outputs" / "instance_future_metrics.csv.gz")
    comp = csv_rows(r119 / "outputs" / "external_comparisons.csv")
    table = csv_rows(r119 / "outputs" / "external_table1.csv")
    prep = load(r119 / "outputs" / "ufcg_prepare_receipt.json")
    errors = []
    ufcg_ok = sum(1 for r in ufcg if r.get("eligible") == "True")
    if len(ufcg) != 108 or ufcg_ok != 48 or len(rnd6) != 24:
        errors.append(f"case rows {len(ufcg)}/{len(rnd6)}; eligible UFCG {ufcg_ok}, expected 108 rows with 48 eligible and 24 Rnd6")
    if len(dep) != 216:
        errors.append(f"deployment rows {len(dep)}, expected 216 (72 tasks x 3 budgets)")
    if len({(r["cohort"], r["slug"], r["budget"]) for r in dep}) != len(dep):
        errors.append("deployment rows are not unique")
    if prep["eligible_projects"] != 12 or prep["eligible_tasks"] != 48:
        errors.append("prepare receipt counts")
    if len(comp) != 84:
        errors.append(f"comparison rows {len(comp)}, expected 84")
    if not table:
        errors.append("table1 is empty")
    return result("PASS" if not errors else "FAIL", errors=errors, ufcg_cases=len(ufcg), ufcg_eligible=sum(1 for r in ufcg if r.get("eligible") == "True"), rnd6_cases=len(rnd6),
                  deployments=len(dep), instance_future_rows=len(fut), comparisons=len(comp), table1_rows=len(table))


def check_once_and_zero_tuning(root: Path):
    r119 = root / "R119"
    log = (r119 / "outputs" / "master.log").read_text(encoding="utf-8-sig")
    code = (r119 / "src" / "run119.py").read_text(encoding="utf-8-sig")
    p0 = (root / "P0" / "07_PROSPECTIVE_EVIDENCE.md").read_text(encoding="utf-8-sig")
    r64 = load(root / "P0" / "r64_decision_seal.json")
    r78 = load(root / "P0" / "r78_qualification_seal.json")
    seal = load(r119 / "outputs" / "prefix_seal.json")
    errors = []
    eval_lines = re.findall(r"R119 EVALUATION COMPLETE:", log)
    if len(eval_lines) != 1:
        errors.append(f"found {len(eval_lines)} evaluation-complete lines")
    # The future worker verifies the task manifest before the future carrier is opened.
    future_at = code.find("Load future carrier (ONLY now, after prefix seal verified!)")
    assert_at = code.find('assert sha_file(mf) == seal["tasks"]')
    if future_at < 0 or assert_at < 0 or assert_at > future_at:
        errors.append("future load is not visibly guarded by the seal hash check")
    if "future_seen=False" not in code.replace(" ", ""):
        errors.append("seal writer does not set future_seen=False")
    if r64.get("R64_future_seen") is not False or r64.get("new_R62_R63_dev_seen") is not False:
        errors.append("R64 decision seal indicates future/dev exposure")
    if r78.get("strict_new_project_wide_n") != 0:
        errors.append("R78 strict-new N is nonzero")
    if not any(x in p0 for x in ("Grade B", "B 级", "strict new N=0")):
        errors.append("P0 prospective document does not state its Grade B/strict-new caveat")
    if seal.get("future_seen") is not False:
        errors.append("prefix seal future_seen is not false")
    # No optimizer or training call in the future-worker code.
    if "optimizer" in code[code.find("def run_future_worker"):].lower():
        errors.append("optimizer appears in the future worker")
    return result("PASS" if not errors else "FAIL", errors=errors, evaluation_complete_lines=len(eval_lines),
                  future_guarded_by_seal=assert_at >= 0 and future_at > assert_at,
                  r64_future_seen=r64.get("R64_future_seen"), r64_new_dev_seen=r64.get("new_R62_R63_dev_seen"),
                  r78_strict_new_n=r78.get("strict_new_project_wide_n"),
                  p0_grade_b_caveat=any(x in p0 for x in ("Grade B", "B 级", "strict new N=0")),
                  model_state_hash_scope="The seal hashes task_meta.json; per-arch source/U50/base/routed state SHA fields are inside those absent files.")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path("original_evidence/UFCG"))
    ap.add_argument("--out", type=Path, default=Path("logs/ufcg_prospective_audit.json"))
    args = ap.parse_args()
    root = args.root.resolve()
    checks = {
        "hash_chain": check_hash_chain(root),
        "chronology": check_chronology(root),
        "prefix_seal": check_seal(root),
        "counts": check_counts(root),
        "once_and_zero_tuning": check_once_and_zero_tuning(root),
    }
    failed = [k for k, v in checks.items() if v["status"] == "FAIL"]
    blocked = ["model_state_hashes"] if checks["prefix_seal"].get("model_state_hashes", "").startswith("BLOCKED") else []
    status = "FAIL" if failed else ("PARTIAL" if blocked else "PASS")
    doc = {
        "status": status,
        "checks": checks,
        "failed": failed,
        "blocked": blocked,
        "records": "Original archived records only; no new deployment, no future read, no retuning.",
        "boundary": "R119's seal is an operational record. It is not a cryptographic proof that no other process read the future; the code-order and one-evaluation checks are supporting evidence.",
    }
    out = args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")
    for name, item in checks.items():
        print(f"{name}: {item['status']}")
    print(f"overall: {status} -> {out.resolve()}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())