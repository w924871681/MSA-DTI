"""Rebuild the Group B evidence counts from the full, sealed validation/check panels."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SCREENING = ROOT / "evidence/recovered/screening/timing_s50_ab_20261104"


def resolve_reference(a_root, run, profiles):
    """Use the sealed A-stage winner, exactly as the historical execution engine."""
    path = a_root / "outputs/stage_a_reference.json"
    require(sha(path) == run["signature"]["a_reference_sha256"], "Changed A reference seal")
    reference = read(path)
    ref_id = reference["architecture_index"]
    for horizon in (1, 4):
        require(profiles[ref_id, horizon][2] == reference["source_checkpoints"][f"H{horizon}"]["sha256"],
                "A reference checkpoint differs from the sealed resource profile")
    return ref_id



def read(path):
    return json.loads(path.read_bytes().decode("utf-8-sig"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tensor_digest(value):
    array = np.ascontiguousarray(value)
    h = hashlib.sha256()
    h.update(array.dtype.str.encode("ascii"))
    h.update(json.dumps(list(array.shape), separators=(",", ":")).encode("ascii"))
    h.update(array.tobytes(order="C"))
    return h.hexdigest()


def require(test, message):
    if not test:
        raise ValueError(message)


def write_csv(path, rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    path.write_bytes(stream.getvalue().encode("utf8"))


def read_profiles(a_root):
    profiles = {}
    with (a_root / "inputs/validation_mse.csv").open(encoding="utf-8-sig", newline="") as stream:
        for r in csv.DictReader(stream):
            key = int(r["arch_id"]), int(r["horizon"])
            profile = int(r["params"]), int(r["operations"]), r["source_sha256"]
            require(profiles.setdefault(key, profile) == profile, f"Changing A resource profile: {key}")
    return profiles


def confirm_panel(raw, name, case, report, panel):
    horizon = case["H"]
    t = case["T"]
    slug = case["slug"]
    if name == "validation":
        # First valid forecast origin after the raw support segment and the 96-step input.
        first = (96 + horizon + case["K"] - 1) + 95
        origins = np.arange(first, t + 1 - horizon, dtype=np.int64)
    else:
        origins = np.arange(t, t + case["B"], dtype=np.int64)
    labels = raw["raw"][origins[:, None] + np.arange(1, horizon + 1), 3]
    valid = np.all(np.isfinite(labels) & (labels >= 0), axis=1)
    expected = (labels[valid] / 100).astype(np.float32)
    observed = panel[f"{name}_targets"]
    require(np.array_equal(origins[valid], panel[f"{name}_origins"]), f"Wrong {name} origins: {slug}")
    require(np.array_equal(expected, observed), f"Wrong {name} labels: {slug}")
    predictions = panel[f"{name}_predictions"]
    require(predictions.shape == (len(report["rows"]), *observed.shape), f"Incorrect {name} shape: {slug}")
    losses = np.square(predictions.astype(np.float64) - observed.astype(np.float64)).mean(axis=2).mean(axis=1)
    require(np.isfinite(losses).all(), f"Invalid {name} losses: {slug}")
    require(np.array_equal(losses, [r[f"{name}_mse"] for r in report["rows"]]), f"Wrong {name} MSE: {slug}")


def verify_case(case, feasible, profiles, reference, cohort, folder, run_sha):
    slug, h = case["slug"], case["H"]
    report = read(folder / "scores.json")
    seal = read(folder / "validation_seal.json")
    require(report["case_id"] == case["case_id"] == seal["case_id"] and
            report["run_sha256"] == seal["run_sha256"] == run_sha and
            report["reference_index"] == seal["reference_index"] == reference and
            report["tier"] == case["tier"], f"Task, run, reference or budget changed: {slug}")
    require(sha(folder / "validation_seal.json") == report["validation_seal_sha256"] and
            sha(folder / "predictions.npz") == report["predictions_sha256"], f"Result hash mismatch: {slug}")
    require([r["arch_id"] for r in report["rows"]] == feasible == seal["feasible_before_loading"],
            f"Feasible set does not match the two budget caps: {slug}")
    require(len(seal["rows"]) == len(feasible), f"Incomplete validation seal: {slug}")
    for row, sealed in zip(report["rows"], seal["rows"]):
        i = row["arch_id"]
        require((row["params"], row["operations"], row["source_sha256"]) == profiles[i, h],
                f"Wrong source or costs: {slug}/A{i}")
        require(row["token"] == f"S50_A{i}" and row["updates"] == 50 and
                "check_mse" not in sealed and sealed == {k: v for k, v in row.items() if k != "check_mse"},
                f"Rows differ from validation-only seal: {slug}/A{i}")
    prefix = cohort / "prefixes" / f"{slug}.bin"
    check = cohort / "check" / f"{slug}.bin"
    require(sha(prefix) == report["prefix_sha256"] == case["prefix_sha256"] and
            sha(check) == report["check_carrier_sha256"] == case["check_sha256"], f"Changed trace: {slug}")
    dtype = np.dtype([("timestamp", "<i8"), ("raw", "<f8", (10,))])
    prefix_bytes = prefix.read_bytes()
    check_bytes = check.read_bytes()
    require(len(prefix_bytes) == (case["T"] + 1) * dtype.itemsize and check_bytes.startswith(prefix_bytes) and
            len(check_bytes) == (case["T"] + case["B"] + h) * dtype.itemsize, f"Time boundary mismatch: {slug}")
    with np.load(folder / "predictions.npz", allow_pickle=False) as panel:
        require(panel["arch_id"].tolist() == feasible, f"Prediction panels do not match rows: {slug}")
        require(tensor_digest(panel["validation_predictions"]) == seal["predictions_tensor_sha256"] and
                tensor_digest(panel["validation_origins"]) == seal["origins_tensor_sha256"],
                f"Final predictions or origins differ from the pre-check validation seal: {slug}")
        confirm_panel(np.frombuffer(prefix_bytes, dtype=dtype), "validation", case, report, panel)
        confirm_panel(np.frombuffer(check_bytes, dtype=dtype), "check", case, report, panel)
    require(sum(r["origin"] == "new" for r in report["rows"]) == report["new_adaptations"] and
            sum(r["origin"] == "verified_prior_adaptation" for r in report["rows"]) ==
            report["verified_prior_adaptations"] and
            report["new_adaptations"] + report["verified_prior_adaptations"] == len(feasible),
            f"Invalid adaptation totals: {slug}")
    return report


def count_wins(rows, ref_id):
    by_arch = {r["arch_id"]: r for r in rows}
    ref = by_arch[ref_id]
    challengers = [r for r in rows if r["arch_id"] != ref_id]
    def best(metric):
        return min(challengers, key=lambda r: (r[metric], r["params"], r["operations"], r["arch_id"]))
    decisions = {"best_check_challenger": None, "check_point": None,
                 "best_validation_challenger": None, "validation_point": None}
    if challengers:
        ch, va = best("check_mse"), best("validation_mse")
        decisions["best_check_challenger"] = ch["arch_id"]
        decisions["best_validation_challenger"] = va["arch_id"]
        if ch["check_mse"] < ref["check_mse"]:
            decisions["check_point"] = ch["arch_id"]
        if va["validation_mse"] < ref["validation_mse"] and va["check_mse"] < ref["check_mse"]:
            decisions["validation_point"] = va["arch_id"]
    return ref, decisions


def aggregate(b_root, a_root, results, output):
    protocol = read(b_root / "protocol.json")
    run = read(results / "engine_run.json")
    cases = read(b_root / "cohort/cases.json")["cases"]
    architectures = protocol["architecture_ids"]
    threshold = protocol["rules"]["threshold"]
    specs = {s["arch_id"]: s for s in read(a_root / "inputs/architecture_space.json")}
    profiles = read_profiles(a_root)
    ref_id = resolve_reference(a_root, run, profiles)
    expected = {(v, h, k) for v in protocol["vm_ids"] for h in protocol["horizons"] for k in protocol["support_windows"]}
    require(len(cases) == len(expected) and {(c["VM"], c["H"], c["K"]) for c in cases} == expected,
            "Incomplete or duplicated cohort")
    require(sha(b_root / "protocol.json") == run["signature"]["protocol_sha256"], "Changed screening protocol")
    require(sha(b_root / "cohort/cases.json") == run["signature"]["cohort_cases_sha256"], "Changed VM manifest")
    require(sha(a_root / "inputs/validation_mse.csv") == run["signature"]["a_resource_csv_sha256"] and
            sha(a_root / "outputs/stage_a_reference.json") == run["signature"]["a_reference_sha256"], "Changed A inputs")
    require(set(protocol["vm_ids"]).isdisjoint(read(a_root / "protocol.json")["vm_ids"]), "A and B overlap")
    missing = [c["slug"] for c in cases if not (results / "cases" / c["slug"] / "scores.json").is_file()]
    require(not missing, f"Incomplete: {len(missing)} missing tasks, first {missing[:5]}")
    counts = {i: {"arch_id": i, "token": f"S50_A{i}", "eligible_tasks": 0, "check_wins": 0,
                  "validation_wins": 0} for i in architectures}
    case_rows, task_scores = [], []
    total_new = total_reused = 0
    for c in cases:
        tier, h = c["tier"], c["H"]
        require(tier == protocol["tier_by_vm"][c["VM"]], f"Budget drift: {c['slug']}")
        cap = protocol["budgets"][tier]
        feasible = [i for i in architectures if profiles[i, h][0] <= cap["parameter_cap"] and
                    profiles[i, h][1] <= cap["operation_cap"]]
        report = verify_case(c, feasible, profiles, ref_id, b_root / "cohort",
                             results / "cases" / c["slug"], run["run_sha256"])
        ref, decision = count_wins(report["rows"], ref_id)
        for i in feasible:
            counts[i]["eligible_tasks"] += 1
        for which, field in [("check_point", "check_wins"), ("validation_point", "validation_wins")]:
            if decision[which] is not None:
                counts[decision[which]][field] += 1
        total_new += report["new_adaptations"]
        total_reused += report["verified_prior_adaptations"]
        case_rows.append({"case_id": c["case_id"], "vm": c["VM"], "horizon": h, "support": c["K"],
                          "tier": tier, "feasible": len(feasible), "reference_validation_mse": ref["validation_mse"],
                          "reference_check_mse": ref["check_mse"], **decision})
        for row in report["rows"]:
            task_scores.append({"case_id": c["case_id"], "arch_id": row["arch_id"],
                                "validation_mse": row["validation_mse"], "check_mse": row["check_mse"],
                                "origin": row["origin"]})
    passed = []
    retained = []
    for i, row in counts.items():
        hit = max(row["check_wins"], row["validation_wins"]) >= threshold
        row["passed_counts"] = int(hit)
        row["retained"] = int(hit or i == ref_id)
        if hit:
            passed.append(i)
        if row["retained"]:
            retained.append(i)
    members = []
    for i in retained:
        paths = {}
        for h in protocol["horizons"]:
            rel = f"native_replay/inputs/checkpoints/H{h}/A{i}.pt"
            require(sha(a_root / rel) == profiles[i, h][2], f"Changed selected source checkpoint A{i}/H{h}")
            paths[f"H{h}"] = {"path_relative_to_A": rel, "sha256": profiles[i, h][2]}
        members.append({**counts[i], "architecture": specs[i], "source_checkpoints": paths})
    summary = {"stage": "B", "screening_comparator": f"S50_A{ref_id}", "vm_count": len(protocol["vm_ids"]),
               "tasks": len(cases), "validation_and_check_rows": len(task_scores), "new_adaptations": total_new,
               "verified_prior_adaptations": total_reused, "threshold_per_evidence_type": threshold,
               "passing_challenger_count": len(passed), "passing_challengers": passed,
               "retained_including_comparator_count": len(retained), "retained_including_comparator": retained,
               "members": members,
               "scope": "Group B screening result. One C1 source-initialized record per retained configuration. "
                        "The comparator is kept once. No second source recipe, deployment default, margin, or E metric is implied."}
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "architecture_counts.csv", list(counts.values()))
    write_csv(output / "case_winners.csv", case_rows)
    write_csv(output / "task_scores.csv", task_scores)
    (output / "retained_bank.json").write_bytes((json.dumps(summary, ensure_ascii=False, indent=2) + "\n").encode())
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "work/screening")
    args = parser.parse_args()
    output = args.output.resolve()
    protected = [ROOT / p for p in ("code", "evidence", "manuscript", "paper_figures", "diagnostics")]
    if any(output == p.resolve() or output.is_relative_to(p.resolve()) for p in protected):
        parser.error("Output must be outside immutable source/input directories")
    a = SCREENING / "A_fresh"
    b = SCREENING / "B_engine"
    got = aggregate(b, a, SCREENING / "B_fresh/results", output)
    for expected in [SCREENING / "B_fresh/outputs/retained_bank.json", ROOT / "code/data/screening_bank.json"]:
        require(got == read(expected), "Screening result differs from frozen bank: " + str(expected))
    require(got["retained_including_comparator"] == read(ROOT / "code/protocol/frozen_config.json")["candidate_bank"],
            "Screened bank differs from the deployment bank")
    report = dict(status="PASS", mode="replay_from_frozen_prediction_panels", comparator=got["screening_comparator"],
                  tasks=got["tasks"], prediction_rows=got["validation_and_check_rows"],
                  retained=got["retained_including_comparator_count"], threshold=got["threshold_per_evidence_type"],
                  legacy_static_reference=read(b / "protocol.json")["screening_reference"]["arch_id"],
                  comparator_source="sealed A_fresh/outputs/stage_a_reference.json", full_retraining=False)
    (output / "verification.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf8")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
