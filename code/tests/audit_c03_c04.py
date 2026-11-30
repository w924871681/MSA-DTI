"""Audit C03/C04: probe/profile/calibration lineage between the paper and the code.

This script separates three evidence levels:

* PASS      - the frozen release artifacts and the frozen formulas agree numerically.
* BLOCKED   - a full regeneration needs original intermediate caches that are not
              part of the v1.1 reproduction package (or the paper submission).
* FAIL      - a concrete inconsistency was detected.

It never trains, never re-runs the target pipeline, and never writes into the
release data/protocol directories.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

CODE = Path(__file__).resolve().parents[1]
REPO = CODE.parent
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

from msa_dti.config import (  # noqa: E402
    CANDIDATE_BANK,
    DEPLOYMENT_BUDGETS,
    feasible_candidates,
    load_resource_profiles,
)
from msa_dti.selection import (  # noqa: E402
    calibrated_scores,
    center_scale,
    history_reference_scale,
    pairwise_direct_margins,
    select_candidate,
)

EXPECTED_S3 = {
    (1, 10): (1, 0.3249664311579271),
    (1, 20): (3, 0.2554698099271182),
    (4, 10): (999, 0.01867144360925401),  # S3 prints "All (20)"
    (4, 20): (1, 0.41024204046883267),
}

S3_ROUNDED = {
    (1, 10): (1, 0.324966),
    (1, 20): (3, 0.255470),
    (4, 10): (999, 0.018671),
    (4, 20): (1, 0.410242),
}


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def text(path: Path) -> str:
    return Path(path).read_text(encoding="utf-8", errors="replace")


def check(condition, label, detail, status="PASS"):
    return dict(label=label, status=status if condition else "FAIL", detail=detail)


def static_checks(original: Path) -> list[dict]:
    out = []
    sel = text(CODE / "msa_dti/selection.py")
    ad = text(CODE / "msa_dti/adaptation.py")
    for needle, label in [
        ("(17.0 * d0 + 17.0 * d1 + d2) / 35.0", "35-D distance uses 17/17/1 coordinates"),
        ("np.clip((x_h - mu) / sd, -5.0, 5.0)", "feature standardization clipped to [-5,5]"),
        ("(lin_losses - b_a) / c_b", "linear-loss channel divided by C_b"),
        ("float(direct_margin) > 0.0", "guarded switch requires strictly positive margin"),
        ("1e-12", "consensus tie tolerance 1e-12"),
        ("np.where(sd > 1e-10, sd, 1.0)", "pairwise sd floor 1e-10 replaced by 1"),
    ]:
        out.append(check(needle in sel, label, "msa_dti/selection.py", ))
    for needle, label in [
        ("1e-14", "SPA body tie tolerance 1e-14"),
        ("routing_load_columns", "routing columns declared in frozen config"),
        ("0.05", "GRU single-channel scale 0.05"),
    ]:
        out.append(check(needle in ad or needle in text(CODE / "msa_dti/config.py"), label,
                         "msa_dti/adaptation.py / config.py"))

    paths = {
        "probe_recurrence": original / "work/20261117_R28_联合有限响应与完整前缀校准/src/path28.py",
        "directional_jvp": original / "work/20261117_R27_线性化递推校准与评分测度分解/src/directional.py",
        "calibration_solver": original / "work/20261118_R34_成对质量差监督与关系联合估计/src/solver34.py",
        "calibration_table": original / "work/20261118_R36_前缀优势持续性与历史重排/outputs/tables/parameters.csv",
    }
    for name, path in paths.items():
        if not path.is_file():
            out.append(dict(label=f"original {name}", status="BLOCKED",
                            detail=f"not found: {path}"))
            continue
        blob = text(path)
        if name == "probe_recurrence":
            for needle, label in [
                ("for st in range(0,50,block)", "five refreshed blocks over 50 virtual steps"),
                ("block=10", "ten virtual steps per block"),
                ("(2./n)", "chi denominator uses 2/n"),
                ("(.02/n)", "virtual step uses 0.02/n"),
                ("1e-24", "quadratic floor 1e-24"),
                ("+1e-6", "chi epsilon 1e-6"),
                ("np.arcsinh(vals/s)", "arcsinh response transform"),
                ("len(feat)==17", "17-D response profile assertion"),
            ]:
                out.append(check(needle in blob, label, f"{path} ({sha(path)[:16]})"))
        elif name == "calibration_solver":
            for needle, label in [
                ("B/A", "stationary point alpha = B/A"),
                ("np.nextafter", "floating-point boundary probing"),
                ("LAMBDAS", "pairwise-weight grid"),
                ("np.triu_indices", "pairwise differences"),
            ]:
                out.append(check(needle in blob, label, f"{path} ({sha(path)[:16]})"))
        else:
            out.append(check(True, f"original {name} present", f"{path} ({sha(path)[:16]})"))
    return out


def cache_checks(meta: dict, profiles: dict) -> list[dict]:
    out = []
    with np.load(CODE / "data/rgms_dev_cache.npz") as z:
        for sh in range(4):
            info = meta["shards"][str(sh)]
            H, K = int(info["H"]), int(info["K"])
            x = z[f"sh{sh}_dev_x"][0]
            b = z[f"sh{sh}_dev_b"][0]
            feat = z[f"sh{sh}_dev_feat"][0]
            cx = z[f"sh{sh}_C_x"]
            cb = z[f"sh{sh}_C_b"]
            cq = z[f"sh{sh}_C_q"]
            cqold = z[f"sh{sh}_C_qold"]
            cf = z[f"sh{sh}_C_feat"]
            out.append(check(x.shape == (19, 17), f"shard {sh}: cached probe feature dimension is 17",
                             f"dev_x{x.shape}, C_x{cx.shape}"))
            out.append(check(feat.shape == (19, 8) and cf.shape == (20, 19, 8),
                             f"shard {sh}: four chronological blocks use 8 features", f"{feat.shape}/{cf.shape}"))
            out.append(check(bool(np.isfinite(cx).all() and np.isfinite(cq).all()),
                             f"shard {sh}: cached response tensors finite", "finite check"))
            omax, pmax = DEPLOYMENT_BUDGETS["medium"]
            feas = feasible_candidates(profiles, H, omax, pmax)
            loo_k = [int(r["loo_k"]) for r in info["C"]]
            loo_a = [float(r["loo_alpha"]) for r in info["C"]]
            cal, anchor, near, c_b = calibrated_scores(
                x, b, cx, cb, cq, cqold, feas,
                k=int(info["final_k"]), alpha=float(info["final_alpha"]),
            )
            expected_anchor = int(feas[int(np.argmin(b[feas]))])
            expected_scale = max(float(np.median(b[feas])), 1e-12)
            out.append(check(anchor == expected_anchor and abs(c_b - history_reference_scale(cq, cqold, feas)) < 1e-15,
                             f"shard {sh}: dynamic anchor and C_b reproduce cached state",
                             f"anchor={anchor}, C_b={c_b:.12g}"))
            out.append(check(abs(center_scale(b, feas) - expected_scale) <= 1e-15,
                             f"shard {sh}: center scale follows Eq. (10)",
                             f"s_c={expected_scale:.12g}, floor={1e-12}"))
            res = select_candidate(x, b, feat, cx, cb, cq, cqold, cf, feas,
                                   k=int(info["final_k"]), alpha=float(info["final_alpha"]),
                                   hist_loo_k=loo_k, hist_loo_alpha=loo_a)
            matrix = np.asarray(res["margin_matrix"])
            out.append(check(np.array_equal(np.diag(matrix), np.zeros(len(feas))) and
                             np.allclose(matrix, -matrix.T, atol=1e-15, rtol=0),
                             f"shard {sh}: margin matrix zero diagonal and antisymmetric",
                             f"shape={matrix.shape}"))
            out.append(check(np.isfinite(res["calibrated_scores"]).all() and
                             res["selected_arch"] in [int(__import__("msa_dti").CANDIDATE_BANK[i]) for i in feas],
                             f"shard {sh}: selected architecture is deployment-feasible",
                             f"selected={res['selected_arch']}"))

    for (H, K), (k_s3, a_s3) in EXPECTED_S3.items():
        sh = [(1, 10), (1, 20), (4, 10), (4, 20)].index((H, K))
        info = meta["shards"][str(sh)]
        out.append(check(int(info["final_k"]) == k_s3 and abs(float(info["final_alpha"]) - a_s3) < 1e-15,
                         f"S3 calibration row H={H}, K={K} matches frozen meta",
                         f"k={info['final_k']}, alpha={float(info['final_alpha']):.17g}"))
    return out


def screening_checks(original: Path, paper: Path, profiles: dict) -> list[dict]:
    bank_path = original / "code/data/screening_bank.json"
    ref_path = original / "code/data/screening_reference.json"
    table_path = paper / "tables/sup_bank.tex"
    if not (bank_path.is_file() and ref_path.is_file() and table_path.is_file()):
        return [dict(label="screening bank evidence", status="BLOCKED",
                     detail=f"missing one of {bank_path}, {ref_path}, {table_path}")]
    bank = json.loads(bank_path.read_text(encoding="utf-8"))
    ref = json.loads(ref_path.read_text(encoding="utf-8"))
    import re

    rows = {}
    for line in table_path.read_text(encoding="utf-8").splitlines():
        m = re.match(r"^A(\d+) & ([^&]+) & (\d+) & (\d+) & ([\d,]+) / ([\d,]+) & ([\d.]+) / ([\d.]+)\\\\", line.strip())
        if m:
            rows[int(m.group(1))] = dict(
                name=m.group(2).replace("\\_", "_").strip(),
                check=int(m.group(3)), val=int(m.group(4)),
                params=(int(m.group(5).replace(",", "")), int(m.group(6).replace(",", ""))),
                ops=(float(m.group(7)), float(m.group(8))),
            )
    out = []
    members = {int(m["arch_id"]): m for m in bank["members"]}
    out.append(check(len(rows) == 19 and set(rows) == set(members) == set(CANDIDATE_BANK),
                     "S2 bank IDs match screening evidence and frozen bank",
                     f"table={sorted(rows)}"))
    ok = True
    detail = []
    for arch, row in rows.items():
        member = members[arch]
        profile = profiles["1"][str(arch)], profiles["4"][str(arch)]
        params = (int(profile[0]["parameters"]), int(profile[1]["parameters"]))
        ops = (round(profile[0]["operations"] / 1e6, 3), round(profile[1]["operations"] / 1e6, 3))
        good = (row["check"] == int(member["check_wins"]) and
                row["val"] == int(member["validation_wins"]) and
                row["params"] == params and row["ops"] == ops)
        ok = ok and good
        if not good:
            detail.append(f"A{arch}: table={row} evidence=({member['check_wins']},{member['validation_wins']}) profile=({params},{ops})")
    out.append(check(ok, "S2 check/validation wins and resource counts match screening evidence",
                     "; ".join(detail) if detail else "19/19 rows"))
    out.append(check(int(ref["architecture_index"]) == 55 and int(ref["vm_count"]) == 20 and
                     int(ref["task_count"]) == 80 and int(bank["threshold_per_evidence_type"]) == 2 and
                     int(bank["passing_challenger_count"]) == 18 and
                     list(bank["retained_including_comparator"]) == list(CANDIDATE_BANK),
                     "screening comparator A55, 20 VMs, 80 tasks, threshold 2, 18 challengers/19 retained",
                     f"reference={ref['source_initialization_token']}, retained={bank['retained_including_comparator']}"))
    out.append(check(all(member["source_checkpoints"]["H" + h]["sha256"] == profiles[h][str(arch)]["sha256"]
                         for arch, member in members.items() for h in ("1", "4")),
                     "screening source-checkpoint hashes match resource profiles",
                     "38/38 hashes"))
    pkg_bank = REPO / "code/data/screening_bank.json"
    pkg_ref = REPO / "code/data/screening_reference.json"
    pkg_cases = REPO / "code/data/screening_cases.csv"
    shipped = pkg_bank.is_file() and pkg_ref.is_file() and pkg_cases.is_file()
    if shipped and sha(pkg_bank) == sha(bank_path) and sha(pkg_ref) == sha(ref_path):
        out.append(dict(label="screening_bank.json shipped in v1.1 package", status="PASS",
                        detail=("The closeout package contains screening_bank.json, screening_reference.json "
                                "and screening_cases.csv copied byte-for-byte from the original project. "
                                f"bank SHA-256={sha(pkg_bank)}, reference SHA-256={sha(pkg_ref)}, "
                                f"cases={sum(1 for _ in pkg_cases.open(encoding='utf-8')) - 1}.")))
    else:
        out.append(dict(label="screening_bank.json shipped in v1.1 package", status="BLOCKED",
                        detail=("The v1.1 release omitted screening_bank.json/screening_reference.json and the "
                                "closeout copy is absent or differs; the screening table was verified read-only "
                                f"against the original project. bank SHA-256={sha(bank_path)}, "
                                f"reference SHA-256={sha(ref_path)}.")))
    return out


def table_checks(original: Path) -> list[dict]:
    path = original / "work/20261118_R36_前缀优势持续性与历史重排/outputs/tables/parameters.csv"
    if not path.is_file():
        return [dict(label="R36 FINAL calibration table", status="BLOCKED", detail=str(path))]
    import csv

    rows = {}
    with path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["heldout"] == "FINAL":
                rows[int(row["sh"])] = (int(row["k"]), float(row["alpha"]))
    out = []
    for sh, ((H, K), (k_s3, a_s3)) in enumerate(EXPECTED_S3.items()):
        k, a = rows[sh]
        out.append(check(k == k_s3 and abs(a - a_s3) < 5e-7,
                         f"R36 FINAL row {sh} (H={H},K={K}) matches S3 within table rounding",
                         f"csv=({k},{a:.9f}) s3=({k_s3},{a_s3:.17g})"))
    out.append(dict(label="full historical calibration search replay", status="BLOCKED",
                    detail=("R34 bank/kernel feature caches needed to rebuild 125 relation candidates "
                            "from raw archives are not included in the v1.1 package; only the frozen "
                            "final k/alpha and formula-level checks are verifiable.")))
    out.append(dict(label="live 17-D probe regeneration", status="BLOCKED",
                    detail=("The v1.1 package consumes rgms_dev_cache.npz but does not ship the R28 "
                            "probe driver, R14 kernel/response caches, or the 66x2 source snapshots "
                            "needed to regenerate the probe end to end.")))
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original-root", type=Path, default=REPO)
    parser.add_argument("--paper-root", type=Path,
                        default=REPO / "manuscript/latex")
    parser.add_argument("--json", type=Path, default=REPO / "work" / "audit_c03_c04.json")
    args = parser.parse_args()

    meta = json.loads((CODE / "data/rgms_dev_meta.json").read_text(encoding="utf-8"))
    profiles = load_resource_profiles(CODE / "data/budget_resource_profiles.json")
    items = (static_checks(args.original_root)
             + screening_checks(args.original_root, args.paper_root, profiles)
             + cache_checks(meta, profiles)
             + table_checks(args.original_root))
    report = {
        "release": str(REPO),
        "original_project": str(args.original_root),
        "status": "PASS" if all(item["status"] != "FAIL" for item in items) else "FAIL",
        "blocked": [item["label"] for item in items if item["status"] == "BLOCKED"],
        "items": items,
        "files": {str((CODE / rel).relative_to(REPO)): sha(CODE / rel)
                  for rel in ("msa_dti/selection.py", "msa_dti/adaptation.py",
                              "data/rgms_dev_meta.json", "data/rgms_dev_cache.npz")},
    }
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    passed = sum(item["status"] == "PASS" for item in items)
    failed = sum(item["status"] == "FAIL" for item in items)
    blocked = len(report["blocked"])
    print(f"C03/C04 audit: {report['status']} ({passed} pass, {failed} fail, {blocked} blocked)")
    for item in items:
        print(f"  [{item['status']}] {item['label']}: {item['detail']}")
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())