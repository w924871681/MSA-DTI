"""Prepare Stage B from the complete frozen historical Cal20, without opening model scores."""
import argparse
from collections import Counter
import hashlib
import itertools
import json
from pathlib import Path
import zipfile

import numpy as np


DTYPE = np.dtype([("timestamp", "<i8"), ("raw", "<f8", (10,))])
TIERS = ("tight", "medium", "loose")
BUDGET = {"tight": (30000, 1500000), "medium": (100000, 5000000), "loose": (500000, 20000000)}
RAW_SHA = "11313f528a0cbcbe57e63162f8ae5a41a9c7e7c1a79872e294ff3c5bbaa2e671"
ROLE_SHA = "6c4f4a88bf35a41b169fa5f0ccb3e7915cd3852be8f739af706c13dd6b7b8240"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def emit(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file():
        require(path.read_bytes() == payload, f"Will not overwrite different artifact: {path}")
    else:
        path.write_bytes(payload)


def save_json(path, data):
    emit(path, (json.dumps(data, ensure_ascii=False, indent=2) + "\n").encode())


def raw_series(blob, start, stop):
    # Identical numerical parsing to the frozen prepare.parse_until for Cal/Eval.
    lines = blob.splitlines()
    rows = []
    for line in lines[start + 1: start + stop + 1]:
        fields = line.decode("utf-8").strip().split(";")
        require(len(fields) == 11, "Wrong Bitbrains column count")
        stamp = float(fields[0])
        require(np.isfinite(stamp) and stamp == int(stamp), "Invalid timestamp")
        values = []
        for field in fields[1:]:
            try:
                values.append(float(field))
            except ValueError:
                values.append(float("nan"))
        rows.append((int(stamp), values))
    a = np.array(rows, dtype=DTYPE)
    require(len(a) == stop and np.all(np.diff(a["timestamp"]) > 0), "Truncated or unordered input")
    return a


def valid(a, origins, h):
    cpu = a["raw"][origins[:, None] + np.arange(1, h + 1), 3]
    return np.all(np.isfinite(cpu) & (cpu >= 0), axis=1)


def run(root, a_root, out):
    historical_roles = root / "paper/data/data_roles.json"
    require(digest(historical_roles.read_bytes()) == ROLE_SHA, "Historical roles changed")
    roles = load(historical_roles)
    a_path = a_root / "inputs/role_manifest.json"
    source, a_ids, b_ids, old_eval = (set(roles[k]) for k in ("source", "development", "calibration", "evaluation"))
    require([len(s) for s in (source, a_ids, b_ids, old_eval)] == [20, 20, 20, 30], "Role counts changed")
    require(all(x.isdisjoint(y) for x, y in itertools.combinations((source, a_ids, b_ids, old_eval), 2)), "Role conflict")
    require(a_ids == set(load(a_path)["group_a"]["vm_ids"]), "A delivery/legacy development mismatch")
    norm_path = root / "data/bitbrains/data/source_normalization.json"
    norm = load(norm_path)
    require(set(norm["source_machine_ids"]) == source, "Normalization from wrong source VMs")
    assignment = root / "protocol/target_tasks.json"
    original = [c for c in load(assignment)["cases"] if c["role"] == "calibration"]
    require(len(original) == 80 and {(c["VM"], c["H"], c["K"]) for c in original}
            == set(itertools.product(b_ids, (1, 4), (10, 20))), "Incomplete 20 by 4 panel")
    expected_path = root / "expected/target_binary_hashes.json"
    expected = load(expected_path)
    archive = root / "data/raw/fastStorage.zip"
    require(digest(archive.read_bytes()) == RAW_SHA, "Unknown raw-data version")
    def by_num(v):
        return int(v.split(":")[1])

    members, cases, tier_counts = [], [], Counter()
    with zipfile.ZipFile(archive) as z:
        for vm in sorted(b_ids, key=by_num):
            group = sorted((c for c in original if c["VM"] == vm), key=lambda c: (c["H"], c["K"]))
            member = group[0]["raw_member"]
            start = group[0]["native_start"]
            require(all(c["raw_member"] == member and c["native_start"] == start for c in group), "Inconsistent VM member")
            blob = z.read(member)
            member_sha = digest(blob)
            require(all(c["member_sha256"] == member_sha for c in group), "Member changed")
            stop = max(c["T"] + c["B"] + c["H"] for c in group)
            raw = raw_series(blob, start, stop)
            vm_hash = digest(vm.encode())
            tier = TIERS[int(vm_hash, 16) % len(TIERS)]
            tier_counts[tier] += 1
            members.append(dict(vm=vm, vm_sha256=vm_hash, member=member,
                                member_sha256=member_sha, native_start=start, tier=tier))
            for c in group:
                h, k, T, B, slug = (c[key] for key in ("H", "K", "T", "B", "slug"))
                n = T + B + h
                require(c["seed"] == 2904 + int(vm_hash[:8], 16) + 37*h + 53*k, "Seed mismatch")
                require(c["bounds"]["validation"][1] == T+1, "Invalid validation boundary")
                require(n <= c["bounds"]["check"][1], "B check enters legacy test segment")
                prefix, full = raw[:T+1].tobytes(), raw[:n].tobytes()
                require(prefix == (root / "data/prefix" / slug / "prefix.bin").read_bytes(), "Raw/archived prefix mismatch")
                require(full == (root / "data/future/calibration" / slug / "future.bin").read_bytes(), "Raw/archived check mismatch")
                require(expected[slug] == {"prefix": digest(prefix), "future": digest(full)}, "Old payload checksum mismatch")
                so = np.arange(95, 95+k)
                val_origins = np.arange(c["bounds"]["validation"][0]+95, T+1-h)
                check_origins = np.arange(T, T+B)
                vm_mask = valid(raw, val_origins, h)
                cm_mask = valid(raw, check_origins, h)
                require(valid(raw, so, h).all() and vm_mask.sum() >= B and vm_mask[-1] and cm_mask.any(), "Incomplete labels")
                require(so[-1]+h < val_origins[0]+1 and val_origins[-1]+h == T and check_origins[0]+1 > T, "Label overlap")
                case = dict(c, role="B", historical_role="calibration", tier=tier,
                            saved_budget_tier=tier, parameter_cap=BUDGET[tier][0], operation_cap=BUDGET[tier][1],
                            prefix_sha256=digest(prefix), check_sha256=digest(full),
                            support_count=k, validation_valid_count=int(vm_mask.sum()),
                            check_origin_count=B, check_valid_count=int(cm_mask.sum()),
                            validation_origins_halfopen=[int(val_origins[0]), int(val_origins[-1]+1)],
                            check_origins_halfopen=[T,T+B], check_target_extent_halfopen=[T+1,n],
                            check_mask_sha256=digest(cm_mask.tobytes()))
                cases.append(case)
                emit(out / "prefixes" / (slug+".bin"), prefix)
                emit(out / "check" / (slug+".bin"), full)
    emit(out / "source_normalization.json", norm_path.read_bytes())
    role_report = dict(group="B", raw_dataset="GWA-T-12 Bitbrains fastStorage (one original CSV per VM)",
                       archive_sha256=RAW_SHA, members=members, vm_ids=sorted(b_ids, key=by_num),
                       historical_role="complete legacy calibration pool",
                       selection_reason="Existing full 20-VM role, reusable real inputs and stored adaptations; no selection by candidate loss. Prior historical exposure.",
                       source_excluded=sorted(source, key=by_num), a_excluded=sorted(a_ids, key=by_num),
                       historic_eval_reserved=sorted(old_eval, key=by_num), all_four_roles_disjoint=True,
                       tier_rule="Existing source-side screening convention: [tight,medium,loose][int(SHA256(canonical VM ID),16)%3]. Assigned to B for this run; not measured hardware.",
                       tier_vm_counts=dict(tier_counts), active_tasks=80, num_vms=20,
                       raw_prefixes_byte_identical_to_legacy_files=80, raw_check_payloads_byte_identical_to_legacy_files=80,
                       new_adaptation_scoring_uses_role="B",
                       note="B uses legacy calibration VM identities. Do not reuse them as C, D, or E of the new protocol. The rolling check starts at origin T; all scored future labels lie after T. Prefix and check live in separate directories. Stage B is offline development, not final testing.",
                       historical_input_sha256={str(f.relative_to(root)):digest(f.read_bytes()) for f in [historical_roles, assignment, norm_path, expected_path]},
                       stage_a_role_manifest_sha256=digest(a_path.read_bytes()))
    save_json(out / "roles.json", role_report)
    save_json(out / "cases.json", {"status":"B_COHORT_READY", "cases":cases})
    print(f"20 VMs; 80 prefixes + check intervals; tiers {dict(tier_counts)}; no role overlap")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-root", type=Path, required=True)
    parser.add_argument("--a-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    run(args.experiment_root, args.a_dir, args.output)
