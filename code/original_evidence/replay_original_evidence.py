"""Replay archived R14/R28/R34 evidence without retraining or retuning.

Checks:
  R28 response profiles: archived NPZ sources + support-only labels reconstructed
  from the provider archive; polynomial and 17-D tail algebra.
  R28 calibration case: archived crossing case and intervention decisions.
  R14 response cache: archive identity, array shapes and pre-adaptation Q identity.
  R34 fit/calibration cache: archived solver outputs recomputed from stored arrays.

Full probe regeneration and full R34 solver replay are NOT performed here; missing
upstream VM inputs are reported as BLOCKED, never fabricated.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def close(a, b, tol=1e-10) -> bool:
    return bool(np.all(np.abs(np.asarray(a, dtype=float) - np.asarray(b, dtype=float)) <= tol))


def result(status: str, **kw):
    return {"status": status, **kw}


def check_r28_profiles(root: Path, faststorage: Path | None):
    base = root / "R28" / "outputs" / "responses" / "E" / "vm1009_H1_K10"
    case_path = root / "R28" / "outputs" / "cases" / "E" / "vm1009_H1_K10.json"
    if not case_path.is_file():
        return result("BLOCKED", reason="R28 archived case JSON is missing")
    case = read(case_path)
    errors = []
    for cand in case["candidates"]:
        npz = base / f"A{cand['arch']}.npz"
        meta = base / f"A{cand['arch']}.json"
        if not npz.is_file() or not meta.is_file():
            return result("BLOCKED", reason=f"archived profile A{cand['arch']} is missing")
        if sha256(npz) != cand["sha256"]:
            errors.append(f"A{cand['arch']}: NPZ SHA mismatch")
    if errors:
        return result("FAIL", checked=len(case["candidates"]), errors=errors)

    # Reconstruct support-only labels from the provider archive; never read the future.
    if faststorage is None or not faststorage.is_file():
        return result("BLOCKED", checked=len(case["candidates"]), reason="provider archive not supplied; polynomial replay not run")
    code_dir = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(code_dir))
    sys.path.insert(0, str(code_dir / "native" / "src"))
    import inputs  # noqa: PLC0415
    from msa_dti_native.prefix import prefix_selection  # noqa: PLC0415

    task = next((c for c in inputs.cases("E") if c["slug"] == "vm1009_H1_K10"), None)
    if task is None:
        return result("BLOCKED", checked=len(case["candidates"]), reason="E task vm1009_H1_K10 absent from protocol")
    try:
        prefix = inputs.carrier("E", task, faststorage, prefix=True)
    except Exception as exc:
        return result("BLOCKED", checked=len(case["candidates"]), reason=f"prefix reconstruction failed: {type(exc).__name__}: {exc}")
    if inputs.digest(prefix) != task["prefix_hash"]:
        return result("FAIL", checked=len(case["candidates"]), errors=["reconstructed prefix hash mismatch"])
    tmp = root.parent / "work" / "tmp" / "vm1009_H1_K10.bin"
    tmp.parent.mkdir(parents=True, exist_ok=True)
    tmp.write_bytes(prefix)
    norm = read(code_dir / "protocol" / "E" / "normalization.json")
    pre = prefix_selection(task, tmp, norm)
    y = pre["yv"].astype(float)

    poly_err, feat_err, shape_err, clip_err, trace_err = [], [], [], [], []
    for cand in case["candidates"]:
        with np.load(base / f"A{cand['arch']}.npz") as z:
            src = z["source"].astype(float)
            ntk = z["ntk"].astype(float)
            end = z["end"].astype(float)
            joint = z["joint"].astype(float)
            clips = z["ntk_clips"].astype(float)
            if not (src.shape == ntk.shape == end.shape == joint.shape == (len(y), 1)):
                shape_err.append(cand["arch"])
                continue
            if not (np.isfinite(src).all() and np.isfinite(ntk).all() and np.isfinite(end).all() and np.isfinite(joint).all()):
                shape_err.append(cand["arch"])
                continue
            res = y - src - ntk
            dj = joint - ntk
            de = end - ntk
            vals = np.array([
                np.mean(res ** 2),
                -2 * np.mean(res * dj),
                np.mean(dj ** 2),
                -2 * np.mean(res * de),
                np.mean(de ** 2),
            ])
            poly = np.asarray(cand["polynomial"], dtype=float)
            poly_err.append(float(np.max(np.abs(vals - poly))))
            feat_err.append(float(np.max(np.abs(np.arcsinh(vals / cand["scale"]) - np.asarray(cand["feature"])[-5:]))))
            if not (0 <= np.min(clips) <= np.max(clips) <= 1):
                clip_err.append(cand["arch"])
            if len(cand["trace"]) != 5 or any(len(b["clips"]) != 10 for b in cand["trace"]):
                trace_err.append(cand["arch"])
    max_poly = max(poly_err) if poly_err else None
    max_feat = max(feat_err) if feat_err else None
    ok = not shape_err and not clip_err and not trace_err and max_poly is not None and max_poly < 1e-9 and max_feat < 1e-9
    q_ok = abs(float(case["numerical_Q_error"])) <= 1e-9 and all(
        case["original_Q_choices"][b] == case["numerical_Q_choices"][b] for b in case["original_Q_choices"]
    )
    return result(
        "PASS" if ok and q_ok else "FAIL",
        checked=len(case["candidates"]),
        candidates=len(case["candidates"]),
        reconstructed_labels=len(y),
        prefix_sha256=inputs.digest(prefix),
        polynomial_max_abs=max_poly,
        feature_tail_max_abs=max_feat,
        shape_errors=shape_err,
        clip_errors=clip_err,
        trace_errors=trace_err,
        q_roundoff=float(case["numerical_Q_error"]),
        choices_equal=bool(q_ok),
    )


def check_r28_crossing(root: Path):
    path = root / "R28" / "outputs" / "calibration_crossing_case.json"
    if not path.is_file():
        return result("BLOCKED", reason="R28 calibration crossing case is missing")
    doc = read(path)
    p46 = np.asarray(doc["polynomial46"], dtype=float)
    p47 = np.asarray(doc["polynomial47"], dtype=float)
    gap = p47 - p46
    roots = np.sort(np.roots([gap[2], gap[1], gap[0]])).tolist()
    root_ok = close(roots, doc["common_alpha_crossing_roots"], 1e-9)
    errs = []
    for row in doc["interventions"]:
        a46 = float(row["alpha46"])
        a47 = float(row["alpha47"])
        q46 = p46[0] + p46[1] * a46 + p46[2] * a46 * a46
        q47 = p47[0] + p47[1] * a47 + p47[2] * a47 * a47
        g = float(q47 - q46)
        chosen = 46 if g > 0 else 47
        if abs(g - float(row["gap47_minus46"])) > 1e-12:
            errs.append(f"gap {row['seed']}/{row['intervention']}")
        if chosen != int(row["chosen"]):
            errs.append(f"choice {row['seed']}/{row['intervention']}")
        if abs(float(doc["actual_quality"][str(chosen)]) - float(row["actual_MSE"])) > 1e-12:
            errs.append(f"actual {row['seed']}/{row['intervention']}")
    return result("PASS" if root_ok and not errs else "FAIL", interventions=len(doc["interventions"]), roots_ok=root_ok, errors=errs)


def check_r14_cache(root: Path):
    cp = root / "R14" / "outputs" / "cache" / "E" / "vm1009_H1_K10.json"
    npz = root / "R14" / "outputs" / "cache" / "E" / "vm1009_H1_K10.npz"
    if not cp.is_file() or not npz.is_file():
        return result("BLOCKED", reason="R14 sample cache JSON/NPZ is missing")
    meta = read(cp)
    if sha256(npz) != meta["sha256"]:
        return result("FAIL", errors=["R14 NPZ SHA mismatch"])
    with np.load(npz) as z:
        bank = z["bank"]
        w = z["w"].astype(float)
        rq = z["rq"].astype(float)
        pre = z["pre_q"].astype(float)
        kss = z["kss"].astype(float)
        kqs = z["kqs"].astype(float)
        mask = z["mask"].astype(float)
        params = z["params"].astype(float)
        feat = z["feat"].astype(float)
    qerr = float(np.max(np.abs(pre - np.sum(w * rq * rq, axis=1))))
    errors = []
    if list(map(int, bank)) != [int(r["arch"]) for r in meta["records"]]:
        errors.append("bank order differs from records")
    if kss.shape != (len(bank), 5, 10, 10) or kqs.shape != (len(bank), 5, 50, 10):
        errors.append("kernel shapes")
    if not np.isfinite(feat).all() or not np.isfinite(params).all():
        errors.append("non-finite features/parameters")
    if not np.isin(mask, [0.0, 1.0]).all() or np.any(params[mask == 1] <= 0) or np.any(params[mask == 0] != 0):
        errors.append("mask/parameter validity")
    if not close(kss, np.swapaxes(kss, -1, -2), 1e-6):
        errors.append("kss not symmetric")
    archs = [int(r["arch"]) for r in meta["records"]]
    if sorted(archs) != [0, 6, 8, 13, 27, 31, 32, 35, 40, 45, 46, 47, 50, 54, 55, 57, 58, 61, 63]:
        errors.append("R14 bank membership")
    return result("PASS" if qerr < 1e-9 and not errors else "FAIL", archives=len(archs), pre_q_max_abs=qerr, errors=errors)


def check_r34(root: Path):
    final = root / "R34" / "outputs" / "final_0.json"
    fit_json = root / "R34" / "outputs" / "fits" / "sh0" / "0_1_2_3_4_5_6_7_8_9_10_11_12_13_14_15_16_17_18_19.json"
    fit_npz = fit_json.with_suffix(".npz")
    if not final.is_file() or not fit_json.is_file() or not fit_npz.is_file():
        return result("BLOCKED", reason="R34 final/fit evidence is missing")
    final_doc = read(final)
    fit = read(fit_json)
    with np.load(fit_npz) as z:
        quality = z["quality"].astype(float)
        scales = z["scales"].astype(float)
    errors = []
    if not close(scales, fit["scales"], 0):
        errors.append("fit scales differ from NPZ")
    checked_sol = 0
    max_risk, max_regret, max_pair, max_obj = 0.0, 0.0, 0.0, 0.0
    for family, cals in fit["calibrations"].items():
        for cal in cals:
            A, B, C = map(float, cal["ABC"])
            oracle = float(cal["oracle"])
            for sol in cal["solutions"]:
                alpha = float(sol["alpha"])
                lam = float(sol["pair_lambda"])
                choices = np.asarray(sol["choices"])
                risk = float(np.sum(quality[np.arange(len(quality))[:, None], choices] / scales[None, :]) / (quality.shape[0] * 3))
                pair = max(0.0, A * alpha * alpha - 2 * B * alpha + C)
                regret = risk - oracle
                obj = regret + lam * pair
                max_risk = max(max_risk, abs(risk - float(sol["risk"])))
                max_regret = max(max_regret, abs(regret - float(sol["regret"])))
                max_pair = max(max_pair, abs(pair - float(sol["pair"])))
                max_obj = max(max_obj, abs(obj - float(sol["objective"])))
                checked_sol += 1
                if int(sol["candidate_index"]) >= int(cal["candidate_count"]):
                    errors.append(f"candidate index {family}")
    for family, spec in final_doc["specs"].items():
        if family == "Response":
            continue
        winners = fit["winners"].get(family, [])
        if not any(
            w["kind"] == spec["kind"]
            and int(w["index"]) == int(spec["index"])
            and abs(float(w["alpha"]) - float(spec["alpha"])) <= 1e-15
            and float(w["risk"]) == float(spec["risk"])
            and float(w["pair_lambda"]) == float(spec["pair_lambda"])
            for w in winners
        ):
            errors.append(f"final spec not in fit winners: {family}")
    ok = max(max_risk, max_regret, max_pair, max_obj) < 1e-9 and not errors
    return result(
        "PASS" if ok else "FAIL",
        families=len(fit["calibrations"]),
        solutions=checked_sol,
        risk_max_abs=max_risk,
        regret_max_abs=max_regret,
        pair_max_abs=max_pair,
        objective_max_abs=max_obj,
        final_winners_checked=len(final_doc["specs"]) - 1,
        errors=errors,
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--evidence-root", type=Path, default=Path("original_evidence"))
    ap.add_argument("--faststorage", type=Path, help="GWA-T-12 fastStorage.zip (read-only)")
    ap.add_argument("--out", type=Path, default=Path("logs/original_evidence_replay.json"))
    args = ap.parse_args()
    root = args.evidence_root.resolve()
    checks = {
        "R28_response_profiles": check_r28_profiles(root, args.faststorage.resolve() if args.faststorage else None),
        "R28_calibration_case": check_r28_crossing(root),
        "R14_response_cache": check_r14_cache(root),
        "R34_fit_calibration": check_r34(root),
    }
    blocked = [k for k, v in checks.items() if v["status"] == "BLOCKED"]
    failed = [k for k, v in checks.items() if v["status"] == "FAIL"]
    status = "FAIL" if failed else ("PARTIAL" if blocked else "PASS")
    doc = {
        "status": status,
        "checks": checks,
        "blocked": blocked,
        "failed": failed,
        "full_probe_regeneration": "BLOCKED: original R27/R28 prefix/spec/probe VM caches and complete runner state are not in this package; archived NPZ profiles are replayed instead.",
        "full_r34_solver_replay": "BLOCKED: R33 calibration NPZ and R30/R24 state receipts are external; the archived fit arrays and solutions are replayed instead.",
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
