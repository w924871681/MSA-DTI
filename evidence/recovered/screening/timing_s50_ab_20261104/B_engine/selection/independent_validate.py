"""Independent CPU audit of the completed B evidence. No imports from the screening engine."""
import argparse
from collections import Counter
import csv
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np


DTYPE = np.dtype([("timestamp", "<i8"), ("raw", "<f8", (10,))])


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(path, key):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        table = list(csv.DictReader(handle))
    indexed = {r[key]: r for r in table}
    require(len(indexed) == len(table), f"Duplicate {key} in {path.name}")
    return indexed


def array_digest(array):
    value = np.ascontiguousarray(array)
    header = value.dtype.str.encode() + json.dumps(list(value.shape), separators=(",", ":")).encode()
    return hashlib.sha256(header + value.tobytes()).hexdigest()


def recalc(prefix, case, full_trace, panel):
    h, k, t, width = (case[field] for field in ("H", "K", "T", "B"))
    origins = (np.arange(96+h+k-1+95, t-h+1, dtype=np.int64) if prefix
               else np.arange(t, t+width, dtype=np.int64))
    future_positions = origins[:, None] + np.arange(1, h+1)
    if prefix:
        require(future_positions.max() == t, f"{case['slug']}: validation label boundary")
    else:
        require(future_positions.min() == t+1 and future_positions.max() == t+width+h-1,
                f"{case['slug']}: check label boundary")
    cpu = full_trace["raw"][future_positions, 3]
    ok = np.all(np.isfinite(cpu) & (cpu >= 0), axis=1)
    expected = (cpu[ok] / 100).astype(np.float32)
    name = "validation" if prefix else "check"
    pred = panel[name + "_predictions"]
    require(np.array_equal(panel[name + "_origins"], origins[ok]) and
            np.array_equal(panel[name + "_targets"], expected), f"{case['slug']}: wrong {name} targets")
    require(pred.ndim == 3 and pred.shape[1:] == expected.shape, f"{case['slug']}: invalid predictions")
    mse = np.square(pred.astype(np.float64) - expected.astype(np.float64)[None, :, :]).mean(2).mean(1)
    require(np.isfinite(mse).all(), f"{case['slug']}: nonfinite {name} MSE")
    return mse


def audit(root):
    cohort, outputs = root / "cohort", root / "outputs"
    protocol, roles = read(root / "protocol.json"), read(cohort / "roles.json")
    b_vms = set(roles["vm_ids"])
    require(len(b_vms) == len(roles["vm_ids"]) == len(protocol["vm_ids"]) == 20 and
            b_vms == set(protocol["vm_ids"]), "Expected complete 20-VM B role")
    exclusions = {key: sorted(b_vms & set(roles[key])) for key in
                  ("a_excluded", "source_excluded", "historic_eval_reserved")}
    require(not any(exclusions.values()), "VM identity overlap")
    architectures = list(protocol["architecture_ids"])
    ref = protocol["screening_reference"]["arch_id"]
    require(architectures == list(range(66)) and ref == 22 and protocol["rules"]["threshold"] == 2,
            "Unexpected comparator, threshold or candidate universe")
    cases = read(cohort / "cases.json")["cases"]
    expected_cases = set(itertools.product(b_vms, (1, 4), (10, 20)))
    require(len(cases) == 80 and {(c["VM"], c["H"], c["K"]) for c in cases} == expected_cases, "Case roles")
    outcomes = rows(outputs / "case_winners.csv", "case_id")
    count_rows = rows(outputs / "architecture_counts.csv", "arch_id")
    require(set(outcomes) == {c["case_id"] for c in cases} and set(count_rows) == set(map(str, architectures)),
            "Missing output cases or configurations")
    eligible, check_counts, val_counts = Counter(), Counter(), Counter()
    budgets = {name: Counter() for name in protocol["budgets"]}
    for case in cases:
        slug, tier = case["slug"], case["tier"]
        folder = root / "results/cases" / slug
        result, seal = read(folder / "scores.json"), read(folder / "validation_seal.json")
        require(tier == protocol["tier_by_vm"][case["VM"]] and result["tier"] == tier and
                result["case_id"] == seal["case_id"] == case["case_id"], f"{slug}: wrong case or tier")
        require(sha(folder / "validation_seal.json") == result["validation_seal_sha256"] and
                sha(folder / "predictions.npz") == result["predictions_sha256"], f"{slug}: result fingerprint")
        prefix = (cohort / "prefixes" / (slug+".bin")).read_bytes()
        check = (cohort / "check" / (slug+".bin")).read_bytes()
        require(hashlib.sha256(prefix).hexdigest() == case["prefix_sha256"] and
                hashlib.sha256(check).hexdigest() == case["check_sha256"] and check.startswith(prefix) and
                len(prefix) == (case["T"]+1)*DTYPE.itemsize, f"{slug}: invalid trace")
        raw = np.frombuffer(check, dtype=DTYPE)
        with np.load(folder / "predictions.npz", allow_pickle=False) as panel:
            ids = list(map(int, panel["arch_id"]))
            require(ids == seal["feasible_before_loading"] == [r["arch_id"] for r in result["rows"]] and
                    ref in ids and len(ids) == len(set(ids)), f"{slug}: feasible identities")
            require(array_digest(panel["validation_predictions"]) == seal["predictions_tensor_sha256"] and
                    array_digest(panel["validation_origins"]) == seal["origins_tensor_sha256"],
                    f"{slug}: validation did not match its pre-check seal")
            val = dict(zip(ids, recalc(True, case, raw, panel), strict=True))
            chk = dict(zip(ids, recalc(False, case, raw, panel), strict=True))
        costs = {}
        numbers = budgets[tier]
        numbers["tasks"] += 1
        cap = protocol["budgets"][tier]
        for score in result["rows"]:
            i = score["arch_id"]
            require(score["params"] <= cap["parameter_cap"] and score["operations"] <= cap["operation_cap"],
                    f"{slug}: over-budget model")
            costs[i] = (score["params"], score["operations"], i)
            require(val[i] == score["validation_mse"] and chk[i] == score["check_mse"], f"{slug}: wrong score")
            eligible[i] += 1
            require(score["origin"] in {"new", "verified_prior_adaptation"}, f"{slug}: unknown provenance")
            numbers[score["origin"]] += 1
        others = set(ids) - {ref}
        def winner(loss, and_validation):
            if not others:
                return None
            i = sorted(others, key=lambda x: (loss[x], *costs[x]))[0]
            return i if chk[i] < chk[ref] and (not and_validation or val[i] < val[ref]) else None
        cp, vp = winner(chk, False), winner(val, True)
        expected = outcomes[case["case_id"]]
        for point, column, tally in ((cp, "check_point", check_counts), (vp, "validation_point", val_counts)):
            require(expected[column] == ("" if point is None else str(point)), f"{slug}: wrong {column}")
            if point is not None:
                tally[point] += 1
    passed = [i for i in architectures if max(check_counts[i], val_counts[i]) >= 2]
    retained = sorted(set(passed) | {ref})
    for i in architectures:
        row = count_rows[str(i)]
        require([int(row[k]) for k in ("check_wins", "validation_wins", "eligible_tasks", "retained")] ==
                [check_counts[i], val_counts[i], eligible[i], int(i in retained)], f"A{i}: count/retention")
    total = read(outputs / "retained_bank.json")
    require(total["passing_challengers"] == passed and total["retained_including_comparator"] == retained and
            total["passing_challenger_count"] == len(passed) and total["retained_including_comparator_count"] == len(retained)
            and [r["arch_id"] for r in total["members"]] == retained, "Final member list mismatch")
    require(total["validation_and_check_rows"] == sum(eligible.values()) and
            total["new_adaptations"] == sum(c["new"] for c in budgets.values()) and
            total["verified_prior_adaptations"] == sum(c["verified_prior_adaptation"] for c in budgets.values()),
            "Aggregate counts mismatch")
    return {"status": "PASS", "validation_method": "CPU, recompute panel MSEs from raw targets and predictions; strict two-count admissions. No model training.",
            "tasks": len(cases), "candidate_rows": sum(eligible.values()), "vm_overlap": exclusions,
            "by_budget": budgets, "passing_challenger_count": len(passed), "passing_challengers": passed,
            "retained_including_comparator_count": len(retained), "retained_including_comparator": retained,
            "output_sha256": {p.name: sha(p) for p in sorted(outputs.iterdir()) if p.is_file()},
            "protocol_sha256": sha(root / "protocol.json"), "cohort_roles_sha256": sha(cohort / "roles.json"),
            "case_manifest_sha256": sha(cohort / "cases.json"), "audit_code_sha256": sha(Path(__file__))}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--b-root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    result = audit(args.b_root)
    dest = args.b_root / "independent_validation.json"
    dest.write_bytes((json.dumps(result, ensure_ascii=False, indent=2) + "\n").encode())
    print(f"PASS: {result['tasks']} tasks, {result['candidate_rows']} fitted records, {result['retained_including_comparator_count']} models retained")
