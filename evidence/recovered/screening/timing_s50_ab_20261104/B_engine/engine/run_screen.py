"""Bitbrains Group B. Filter before loading weights; seal validation before check scoring."""
import argparse
import csv
import hashlib
import json
import os
import platform
import sys
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

sys.dont_write_bytecode = True
for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ.pop("MSADTI_OUTPUT", None)
B_ROOT = Path(__file__).resolve().parents[1]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()


def save(path, value):
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")


@contextmanager
def guard(path, blocking):
    """Kernel locks are released even if a worker is killed. The file alone is not a lock."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as handle:
        if handle.tell() == 0:
            handle.write(b"0")
            handle.flush()
        handle.seek(0)
        if os.name == "nt":
            import msvcrt
            try:
                msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK if blocking else msvcrt.LK_NBLCK, 1)
            except OSError:
                if blocking:
                    raise
                yield False
                return
        else:
            import fcntl
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
            except BlockingIOError:
                yield False
                return
        try:
            yield True
        finally:
            if os.name == "nt":
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle, fcntl.LOCK_UN)


def runtime(native):
    sys.path.insert(0, str(native / "src"))
    import numpy as np
    import torch
    from configs.main_cfg import CFG
    from core.space import enumerate_A_base, build_model
    from core.methods.ours.stage2_runtime import candidate_backend_context, configure_stage2_runtime
    from msa_dti.randomness import seed_all
    from msa_dti.features import causal_features, array_sha256
    from msa_dti.prefix import prefix_selection, DTYPE
    require(torch.cuda.is_available(), "CUDA required for the declared Group B protocol")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    device = torch.device("cuda")
    configure_stage2_runtime(device, "gru-native")
    archs = enumerate_A_base(CFG.arch)
    return locals()


def profiles(a_root):
    result = {}
    with (a_root / "inputs/validation_mse.csv").open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            key = int(row["arch_id"]), int(row["horizon"])
            profile = int(row["params"]), int(row["operations"]), row["source_sha256"]
            require(result.setdefault(key, profile) == profile, f"Inconsistent frozen resource or source profile: {key}")
    require(set(result) == {(i,h) for i in range(66) for h in (1,4)}, "Missing A source or resource profile")
    return result


def check_inputs(case, cohort, prefix, norm, rt):
    """This function is first called after validation_seal.json is closed and hashed."""
    np = rt["np"]
    tail = cohort / "check" / (case["slug"] + ".bin")
    data = tail.read_bytes()
    require(data.startswith(prefix.read_bytes()), "The check trace does not start with the sealed prefix")
    t, b, h = case["T"], case["B"], case["H"]
    rows = np.frombuffer(data, dtype=rt["DTYPE"])
    require(len(rows) == t+b+h, "Check traces must end with the last required label")
    origins = np.arange(t, t+b, dtype=np.int64)
    indices = origins[:, None] + np.arange(1, h+1, dtype=np.int64)
    require(int(indices.min()) > t, "Check labels overlap observed validation labels")
    cpu = rows["raw"][indices, 3]
    valid = np.all(np.isfinite(cpu) & (cpu >= 0), axis=1)
    require(bool(valid.any()), "Empty check set")
    features = rt["causal_features"](rows["timestamp"], rows["raw"], norm)
    x = np.stack([features[i-95:i+1] for i in origins]).astype(np.float32)
    return x, (cpu/100).astype(np.float32), valid, origins, hashlib.sha256(data).hexdigest()


def mse(predictions, targets, rt):
    np = rt["np"]
    require(predictions.shape == targets.shape and len(targets) > 0, "Prediction/label shape mismatch")
    value = float(np.square(predictions.astype(np.float64)-targets.astype(np.float64)).mean(1).mean())
    require(np.isfinite(value) and value >= 0, "Invalid MSE")
    return value


def adapt(model, xs, ys, seed, rt):
    torch = rt["torch"]
    rt["seed_all"](seed, rt["device"])
    optimizer = torch.optim.SGD(model.parameters(), lr=.01)
    for _ in range(50):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss = ((model(xs) - ys) ** 2).mean()
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite support loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step()
    model.eval()


def score_case(case, args, bank, rt, reuse, run_sha):
    np, torch, device = rt["np"], rt["torch"], rt["device"]
    slug, h, seed = case["slug"], case["H"], case["seed"]
    require(Path(slug).name == slug and slug not in (".",".."), "Invalid task slug")
    tier = case.get("tier", case.get("budget"))
    cap = bank["budgets"][tier]
    require(case["parameter_cap"] == cap["parameter_cap"] and case["operation_cap"] == cap["operation_cap"],
            "Cohort caps differ from the frozen budget profile")
    feasible = [i for i in range(66) if bank["profiles"][i,h][0] <= cap["parameter_cap"]
                and bank["profiles"][i,h][1] <= cap["operation_cap"]]
    require(bank["reference"] in feasible, "A-selected comparator is not feasible on this B task")
    folder = args.output / "cases" / slug
    if folder.exists():
        old = read(folder/"scores.json")
        require(old["run_sha256"] == run_sha and old["case_id"] == case["case_id"]
                and old["predictions_sha256"] == sha(folder/"predictions.npz")
                and old["validation_seal_sha256"] == sha(folder/"validation_seal.json")
                and [r["arch_id"] for r in old["rows"]] == feasible, f"Invalid completed task: {slug}")
        print(f"resume {slug}", flush=True)
        return
    started = time.monotonic()
    stage = args.output / ".work" / slug
    stage.mkdir(parents=True, exist_ok=True)
    prefix = args.cohort_root / "prefixes" / (slug+".bin")
    prefix_sha = sha(prefix)
    require(prefix_sha == bank["prefixes"][slug], f"Sealed prefix changed: {slug}")
    d = rt["prefix_selection"](case, prefix, bank["norm"])
    require(len(d["origins"]) == case["validation_valid_count"] and len(d["Xs"]) == case["support_count"],
            "Prefix windows differ from the cohort record")
    xs, ys, xv = [torch.from_numpy(d[k]).to(device).contiguous() for k in ("Xs", "ys", "Xv")]
    rows, models, validation_predictions = [], {}, []
    for i in feasible:
        params, ops, source_sha = bank["profiles"][i,h]
        candidate = reuse.lookup(case, i, source_sha, prefix_sha, d["yv"], d["origins"]) if reuse else None
        source = args.a_root/"native_replay"/"inputs"/"checkpoints"/f"H{h}"/f"A{i}.pt"
        rt["seed_all"](seed, device)
        model = rt["build_model"](rt["archs"][i], input_dim=25, H=h, L=96, device=str(device))
        with rt["candidate_backend_context"](rt["archs"][i], device, "gru-native"):
            if candidate is None:
                if (i,h) not in bank["cache"]:
                    require(sha(source) == source_sha, f"Changed source checkpoint: {source.name}")
                    bank["cache"][i,h] = torch.load(source, map_location="cpu", weights_only=True)["state_dict"]
                model.load_state_dict(bank["cache"][i,h], strict=True)
                adapt(model, xs, ys, seed, rt)
            else:
                state = torch.load(candidate["state_path"], map_location="cpu", weights_only=True)
                model.load_state_dict(state.get("state_dict",state), strict=True)
            model.eval()
            with torch.no_grad():
                pred = model(xv).detach().cpu().numpy()
        vmse = mse(pred, d["yv"], rt)
        state_sha = digest({name: rt["array_sha256"](v.detach().cpu().numpy())
                            for name,v in model.state_dict().items()})
        row = {"arch_id":i, "token":f"S50_A{i}", "params":params, "operations":ops,
               "source_sha256":source_sha, "state_tensor_sha256":state_sha, "validation_mse":vmse,
               "updates":50, "origin":"new" if candidate is None else "verified_prior_adaptation"}
        if candidate is not None:
            require(np.array_equal(pred, candidate["predictions"]) and vmse == candidate["validation_mse"]
                    and state_sha == candidate["state_tensor_sha256"], f"Prior adaptation failed exact replay on {slug}/A{i}")
            row["prior_state_sha256"] = candidate["state_sha256"]
            row["prior_validation_npz_sha256"] = candidate["validation_npz_sha256"]
            row["prior_candidate_manifest_sha256"] = candidate["candidate_manifest_sha256"]
        models[i] = model
        rows.append(row)
        validation_predictions.append(pred)
    vp = np.stack(validation_predictions)
    seal = {"case_id":case["case_id"], "run_sha256":run_sha, "prefix_sha256":prefix_sha,
            "reference_index":bank["reference"], "tier":tier, "feasible_before_loading":feasible,
            "validation_windows":len(d["origins"]), "predictions_tensor_sha256":rt["array_sha256"](vp),
            "origins_tensor_sha256":rt["array_sha256"](d["origins"]), "rows":rows}
    save(stage/"validation_seal.json",seal)
    seal_sha = sha(stage/"validation_seal.json")
    xc, yc, valid, origins, raw_check_sha = check_inputs(case,args.cohort_root,prefix,bank["norm"],rt)
    require(raw_check_sha==bank["checks"][slug], f"Sealed B check carrier changed: {slug}")
    require(int(valid.sum()) == case["check_valid_count"], "Check windows differ from the cohort record")
    xc = torch.from_numpy(xc).to(device).contiguous()
    check_preds = []
    for row in rows:
        i = row["arch_id"]
        model = models[i]
        with rt["candidate_backend_context"](rt["archs"][i], device, "gru-native"), torch.no_grad():
            cp = model(xc).detach().cpu().numpy()[valid]
        row["check_mse"] = mse(cp, yc[valid], rt)
        check_preds.append(cp)
    np.savez_compressed(stage/"predictions.npz", arch_id=np.array(feasible), validation_predictions=vp,
                        validation_targets=d["yv"], validation_origins=d["origins"],
                        check_predictions=np.stack(check_preds), check_targets=yc[valid], check_origins=origins[valid])
    report = {"status":"PASS","run_sha256":run_sha,"case_id":case["case_id"],"VM":case["VM"],"slug":slug,
              "H":h,"K":case["K"],"seed":seed,"T":case["T"],"B":case["B"],"tier":tier,
              "reference_index":bank["reference"],"reference_token":f"S50_A{bank['reference']}",
              "feasible_count":len(feasible),"new_adaptations":sum(r["origin"]=="new" for r in rows),
              "verified_prior_adaptations":sum(r["origin"]!="new" for r in rows),
              "validation_windows":len(d["origins"]),"check_windows":int(valid.sum()),
              "prefix_sha256":prefix_sha,"check_carrier_sha256":raw_check_sha,"validation_seal_sha256":seal_sha,
              "predictions_sha256":sha(stage/"predictions.npz"), "elapsed_seconds_including_io":time.monotonic()-started,
              "rows":rows}
    save(stage/"scores.json",report)
    folder.parent.mkdir(parents=True,exist_ok=True)
    stage.rename(folder)
    print(f"{slug} {tier} feasible={len(feasible)} newly_adapted={report['new_adaptations']} "
          f"reused={report['verified_prior_adaptations']} {report['elapsed_seconds_including_io']:.1f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a-root", type=Path, required=True)
    parser.add_argument("--cohort-root", type=Path, default=B_ROOT/"cohort")
    parser.add_argument("--protocol", type=Path, default=B_ROOT/"protocol.json")
    parser.add_argument("--output", type=Path, default=B_ROOT/"results")
    parser.add_argument("--reuse-root", type=Path, help="Historical project for byte-verified prior adaptations")
    parser.add_argument("--only-case", action="append", help="Run complete candidate sets for named pilot case(s)")
    parser.add_argument("--worker-index", type=int, default=0)
    parser.add_argument("--worker-count", type=int, default=1)
    args = parser.parse_args()
    require(0 <= args.worker_index < args.worker_count, "Invalid worker index/count")
    cases_path = args.cohort_root/"cases.json"
    cases = read(cases_path)["cases"]
    require(len({c["slug"] for c in cases})==len(cases), "Duplicate cohort case")
    a_inputs = args.a_root/"native_replay"/"inputs"
    reference_path = args.a_root/"outputs"/"stage_a_reference.json"
    resource_path = args.a_root/"inputs"/"validation_mse.csv"
    norm_path = a_inputs/"normalization.json"
    reference = read(reference_path)
    prof = profiles(args.a_root)
    for h in [1,4]:
        require(prof[reference["architecture_index"],h][2]==reference["source_checkpoints"][f"H{h}"]["sha256"],
                "Group A reference weights do not match input profiles")
    scaler_hash = read(a_inputs/"sha256.json")["normalization.json"]
    require(sha(norm_path) == scaler_hash, "Changed normalization")
    rt = runtime(args.a_root/"native_replay")
    # Only hash precomputed provenance from the cohort manifest here. Do not read check files before a case's validation seal.
    bank = {"reference":reference["architecture_index"], "profiles":prof, "norm":read(norm_path), "cache":{},
            "budgets":read(args.a_root/"protocol.json")["budgets"],
            "prefixes":{c["slug"]:c["prefix_sha256"] for c in cases},
            "checks":{c["slug"]:c["check_sha256"] for c in cases}}
    signature = {"engine_sha256":sha(Path(__file__)), "cohort_cases_sha256":sha(cases_path),
                 "protocol_sha256":sha(args.protocol), "a_reference_sha256":sha(reference_path),
                 "a_resource_csv_sha256":sha(resource_path),"a_protocol_sha256":sha(args.a_root/"protocol.json"),
                 "normalization_sha256":scaler_hash, "python":platform.python_version(),
                 "torch":str(rt["torch"].__version__),"numpy":rt["np"].__version__,
                 "cuda":rt["torch"].version.cuda,"gpu":rt["torch"].cuda.get_device_name(0),
                 "check_version":"first B rolling origins starting at selection position T; complete valid horizons only"}
    reuse = None
    if args.reuse_root:
        sys.path.insert(0,str(Path(__file__).resolve().parent))
        from reuse_matched import MatchedCache
        reuse = MatchedCache(args.reuse_root)
        signature["prior_reuse_code_sha256"] = sha(Path(__file__).with_name("reuse_matched.py"))
    run_sha = digest(signature)
    args.output.mkdir(parents=True,exist_ok=True)
    manifest = args.output/"engine_run.json"
    with guard(args.output/".locks"/"run.guard",True):
        if manifest.exists():
            require(read(manifest)["run_sha256"] == run_sha, "Run signature differs from existing results")
        else:
            temp = manifest.with_suffix(".pending")
            save(temp,{"run_sha256":run_sha,"signature":signature,"started_utc":datetime.now(timezone.utc).isoformat()})
            os.replace(temp,manifest)
    if args.only_case:
        wanted = set(args.only_case)
        require(wanted <= {c["slug"] for c in cases}, "Unknown pilot case")
        cases = [c for c in cases if c["slug"] in wanted]
    tasks = cases[args.worker_index::args.worker_count]
    for case in tasks:
        with guard(args.output/".locks"/(case["slug"]+".guard"),False) as acquired:
            if acquired:
                score_case(case,args,bank,rt,reuse,run_sha)
    print(f"worker {args.worker_index}/{args.worker_count} finished", flush=True)


if __name__ == "__main__":
    main()
