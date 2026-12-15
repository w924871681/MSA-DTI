"""Run frozen MSA-DTI (RGMS selection + SPA structure-preserving adaptation) on target centers.

The target-side procedure is executed in four separate phases per task:

1. ``prepare`` reads the verified prefix payload and reconstructs the support and
   validation splits.  For Bitbrains this phase decodes the provider archive; the
   prefix hash is checked before any downstream step.
2. ``decide`` runs RGMS selection, the frozen ``base02`` early adaptation and SPA
   for every budget.  It only reads the prefix file, the frozen selection cache
   and source checkpoints.  Deployed state dictionaries and their SHA-256 digests
   are sealed to disk together with the selection record.
3. ``seal`` writes one decision record per task, after all budgets of that task
   have been decided.
4. ``score`` opens the future evaluation carrier only after the decision record
   has been sealed, verifies its hash, and scores the sealed deployments.

``inputs.carrier(..., prefix=False)`` and ``inputs.truth`` refuse future access
unless the caller explicitly passes ``allow_future=True``; only the scoring phase
and the data-preparation path set that flag.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import torch

CODE_DIR = Path(__file__).resolve().parent
REPO_ROOT = CODE_DIR.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))
if str(CODE_DIR / "native" / "src") not in sys.path:
    sys.path.append(str(CODE_DIR / "native" / "src"))

from inputs import TIERS, WORK, carrier, cases, digest, metrics, read, truth, require_azure_split  # noqa: E402
from msa_dti.adaptation import adapt_model_spa, early_stop_base02, extract_hidden_and_pred  # noqa: E402
from msa_dti.config import (  # noqa: E402
    CANDIDATE_BANK,
    DEPLOYMENT_BUDGETS,
    HORIZON_SUPPORT_GRID,
    feasible_candidates,
    load_resource_profiles,
)
from msa_dti.selection import (  # noqa: E402
    InsufficientHistoryError,
    InvalidSelectionInputError,
    NoFeasibleCandidateError,
    select_candidate,
)
from msa_dti_native import runtime as rt  # noqa: E402
from msa_dti_native.features import causal_features  # noqa: E402
from msa_dti_native.prefix import DTYPE, prefix_selection  # noqa: E402

DATA_DIR = CODE_DIR / "data"
PROTO_DIR = CODE_DIR / "protocol"

FROZEN_CACHE_FILES = (
    "code/data/rgms_dev_cache.npz",
    "code/data/rgms_dev_meta.json",
    "code/data/budget_resource_profiles.json",
    "code/protocol/frozen_config.json",
)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def verify_frozen_manifest(root: Path | None = None) -> dict[str, str]:
    """Reject execution when the frozen cache/config files do not match SHA256SUMS."""
    root = Path(root) if root is not None else REPO_ROOT
    manifest = root / "SHA256SUMS"
    if not manifest.is_file():
        raise FileNotFoundError(
            "SHA256SUMS is required to verify the frozen selection cache and config; "
            "run from an MSA-DTI final reproduction package."
        )
    entries: dict[str, str] = {}
    for line in manifest.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        digest_hex, name = line.split(maxsplit=1)
        entries[name.lstrip("*")] = digest_hex
    hashes = {}
    for rel in FROZEN_CACHE_FILES:
        if rel not in entries:
            raise RuntimeError(f"Frozen file {rel} is not listed in SHA256SUMS")
        got = file_sha256(root / rel)
        if got != entries[rel]:
            raise RuntimeError(
                f"Frozen file hash mismatch for {rel}: {got} != {entries[rel]}"
            )
        hashes[rel] = got
    return hashes


def tensor_state_sha(state: dict[str, torch.Tensor]) -> str:
    h = hashlib.sha256()
    for name in sorted(state):
        tensor = state[name].detach().cpu()
        h.update(name.encode())
        h.update(str(tuple(tensor.shape)).encode())
        h.update(str(tensor.dtype).encode())
        h.update(np.ascontiguousarray(tensor.numpy()).tobytes())
    return h.hexdigest()


def _checkpoint_candidates(weights_dir: Path, horizon: int, arch_id: int) -> list[Path]:
    return [
        weights_dir / f"H{horizon}_A{arch_id}.pt",
        weights_dir / "msa" / f"strong_H{horizon}_A{arch_id}.pt",
        weights_dir / f"strong_H{horizon}_A{arch_id}.pt",
        weights_dir / f"H{horizon}" / f"A{arch_id}.pt",
        weights_dir / "checkpoints" / f"H{horizon}" / f"A{arch_id}.pt",
    ]


def load_source_state_verified(
    weights_dir: Path,
    horizon: int,
    arch_id: int,
    profiles: dict | None = None,
) -> tuple[dict[str, torch.Tensor], Path, str]:
    """Load one source checkpoint and verify its file digest against the frozen profile.

    The resource profile records ``sha256`` and ``parameters`` for every
    horizon/architecture pair.  A checkpoint is accepted only when its file hash
    matches the profile and the state dictionary contains exactly the recorded
    number of parameters.
    """
    if profiles is None:
        profiles = load_resource_profiles(DATA_DIR / "budget_resource_profiles.json")
    entry = profiles[str(horizon)][str(arch_id)]
    expected_sha = str(entry["sha256"])
    expected_params = int(entry["parameters"])
    chosen = next((p for p in _checkpoint_candidates(Path(weights_dir), horizon, arch_id) if p.is_file()), None)
    if chosen is None:
        raise FileNotFoundError(
            f"Source checkpoint for H={horizon}, A{arch_id} not found under {weights_dir}"
        )
    got_sha = file_sha256(chosen)
    if got_sha != expected_sha:
        raise ValueError(
            f"Source checkpoint identity mismatch for H={horizon}, A{arch_id}: "
            f"{chosen} has SHA-256 {got_sha}, frozen profile expects {expected_sha}"
        )
    obj = torch.load(chosen, map_location="cpu", weights_only=True)
    state = obj["state_dict"] if isinstance(obj, dict) and "state_dict" in obj else obj
    if not isinstance(state, dict) or not state:
        raise ValueError(f"Checkpoint {chosen} does not contain a state dictionary")
    numel = int(sum(int(t.numel()) for t in state.values()))
    if numel != expected_params:
        raise ValueError(
            f"Checkpoint {chosen} has {numel} parameters, frozen profile expects {expected_params}"
        )
    if not all(torch.isfinite(t).all() for t in state.values() if torch.is_floating_point(t)):
        raise ValueError(f"Checkpoint {chosen} contains non-finite weights")
    return state, chosen, got_sha


def load_source_state(weights_dir: Path, horizon: int, arch_id: int,
                      profiles: dict | None = None) -> dict[str, torch.Tensor]:
    """Backward-compatible wrapper returning only the verified state dictionary."""
    state, _, _ = load_source_state_verified(weights_dir, horizon, arch_id, profiles)
    return state


@lru_cache(maxsize=1)
def frozen_cache_hashes() -> dict[str, str]:
    return verify_frozen_manifest()


def select_rgms_from_cache(
    stage: str,
    slug: str,
    horizon: int,
    support_k: int,
    budget: str,
    feasible: list[int] | None = None,
) -> dict:
    """Run exact frozen RGMS selection for one (stage, slug, budget) using rgms_dev_cache.npz."""
    meta = read(DATA_DIR / "rgms_dev_meta.json")
    profiles = load_resource_profiles(DATA_DIR / "budget_resource_profiles.json")
    sh = HORIZON_SUPPORT_GRID.index((int(horizon), int(support_k)))
    sinfo = meta["shards"][str(sh)]
    if len(sinfo["C"]) < 2:
        raise InsufficientHistoryError(
            f"Shard {(horizon, support_k)} has {len(sinfo['C'])} donor centers; "
            "the complete leave-one-center-out RGMS pipeline requires at least two."
        )
    dev_matches = [
        idx for idx, row in enumerate(sinfo["dev"]) if row["stage"] == stage and row["slug"] == slug
    ]
    if not dev_matches:
        raise InvalidSelectionInputError(
            f"No frozen RGMS state for {stage}/{slug} in shard {(horizon, support_k)}."
        )
    dev_idx = dev_matches[0]
    omax, pmax = DEPLOYMENT_BUDGETS[budget]
    feas = feasible_candidates(profiles, horizon, omax, pmax) if feasible is None else list(feasible)
    if not feas:
        raise NoFeasibleCandidateError(
            f"No deployment-feasible candidate for {stage}/{slug}/{budget} (H={horizon}, K={support_k})."
        )
    loo_k = [r["loo_k"] for r in sinfo["C"]]
    loo_a = [r["loo_alpha"] for r in sinfo["C"]]

    with np.load(DATA_DIR / "rgms_dev_cache.npz") as z:
        return select_candidate(
            z[f"sh{sh}_dev_x"][dev_idx],
            z[f"sh{sh}_dev_b"][dev_idx],
            z[f"sh{sh}_dev_feat"][dev_idx],
            z[f"sh{sh}_C_x"],
            z[f"sh{sh}_C_b"],
            z[f"sh{sh}_C_q"],
            z[f"sh{sh}_C_qold"],
            z[f"sh{sh}_C_feat"],
            feas,
            k=sinfo["final_k"],
            alpha=sinfo["final_alpha"],
            hist_loo_k=loo_k,
            hist_loo_alpha=loo_a,
        )


def run_spa_fixture(device: torch.device) -> int:
    """Execute live SPA verification on the bundled 3-instance Bitbrains E fixture."""
    fix_dir = DATA_DIR / "spa_fixture"
    manifest = read(fix_dir / "manifest.json")
    for item in manifest:
        stem = item["stem"]
        arch_id = int(item["arch_id"])
        H = int(item["H"])
        fam = str(item["family"])
        base_sd = torch.load(fix_dir / f"{stem}_base02.pt", map_location="cpu", weights_only=True)
        with np.load(fix_dir / f"{stem}_data.npz") as d:
            xs, ys, xv, yv, xfut, yfut = d["Xs"], d["ys"], d["Xv"], d["yv"], d["Xfut"], d["yfut"]

        model = rt.build(arch_id, H, base_sd, int(item["seed"]), device=device).to(device)
        res = adapt_model_spa(model, fam, base_sd, xs, ys, xv, yv, device=device)
        model.load_state_dict(res["deployed_state_dict"], strict=True)
        _, _, pred_fut, _, _ = extract_hidden_and_pred(model, torch.from_numpy(xfut).to(device))
        fut_mse = float(np.square(pred_fut.astype(np.float64) - yfut.astype(np.float64)).mean())

        assert res["topology_invariant"], f"{stem}: topology invariance violated"
        assert res["selected_body"] == item["expected_body"], (
            f"{stem}: body {res['selected_body']} != {item['expected_body']}"
        )
        assert res["winning_families"] == item["expected_families"], (
            f"{stem}: families {res['winning_families']} != {item['expected_families']}"
        )
        assert res["winning_actions"] == item["expected_actions"], (
            f"{stem}: actions {res['winning_actions']} != {item['expected_actions']}"
        )
        rel_val = abs(res["val_mse"] - item["expected_val_mse"]) / max(item["expected_val_mse"], 1e-15)
        rel_fut = abs(fut_mse - item["expected_future_mse"]) / max(item["expected_future_mse"], 1e-15)
        assert rel_val < 1e-4, f"{stem}: val_mse rel diff {rel_val:.3e}"
        assert rel_fut < 1e-4, f"{stem}: future_mse rel diff {rel_fut:.3e}"
        print(
            f"PASS [{item['tag']}] {stem}: body={res['selected_body']} "
            f"j*={res['routed_info']['low1']['j']} val_rel={rel_val:.2e} fut_rel={rel_fut:.2e}"
        )
    return 0


def _write_json(path: Path, doc: dict) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".pending")
    tmp.write_text(json.dumps(doc, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    tmp.replace(path)
    return file_sha256(path)


def _access(log_path: Path, event: str, **fields) -> None:
    record = dict(utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), event=event, **fields)
    with log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def prepare_prefix(stage: str, c: dict, bitbrains: Path | None, tmp_dir: Path) -> tuple[Path, dict]:
    """Phase 1: turn the verified prefix payload into a file used by the decision phase."""
    pre_bytes = carrier(stage, c, bitbrains, prefix=True)
    if digest(pre_bytes) != c["prefix_hash"]:
        raise ValueError(f"Prefix SHA-256 mismatch for {c['slug']}")
    pre_path = tmp_dir / f"{c['slug']}.bin"
    pre_path.write_bytes(pre_bytes)
    pref = prefix_selection(c, pre_path, read(PROTO_DIR / "E" / "normalization.json"))
    return pre_path, pref


def decide_task(
    stage: str,
    c: dict,
    pref: dict,
    budgets: list[str],
    device: torch.device,
    weights_dir: Path,
    profiles: dict,
    seal_dir: Path,
    source_mode: str = "frozen",
) -> list[dict]:
    """Phase 2: run all budget decisions and adaptations without touching future data."""
    xs = ys = xv = yv = None
    adapted_cache: dict[int, dict] = {}
    sealed: list[dict] = []
    task_dir = seal_dir / stage / c["slug"]
    for budget in budgets:
        omax, pmax = DEPLOYMENT_BUDGETS[budget]
        feas = feasible_candidates(profiles, int(c["H"]), omax, pmax)
        if not feas:
            sealed.append(dict(
                budget=budget,
                status="terminated_no_feasible_candidate",
                H=int(c["H"]), K=int(c["K"]),
                feasible=[],
            ))
            continue
        try:
            sel = select_rgms_from_cache(
                stage, c["slug"], int(c["H"]), int(c["K"]), budget, feasible=feas
            )
        except (NoFeasibleCandidateError, InsufficientHistoryError, InvalidSelectionInputError) as error:
            sealed.append(dict(
                budget=budget,
                status=f"terminated_{error.__class__.__name__}",
                error=str(error),
                H=int(c["H"]), K=int(c["K"]),
                feasible=[int(i) for i in feas],
            ))
            continue
        arch_id = int(sel["selected_arch"])
        if arch_id not in adapted_cache:
            if xs is None:
                xs, ys, xv, yv = pref["Xs"], pref["ys"], pref["Xv"], pref["yv"]
            sd0, ckpt_path, ckpt_sha = load_source_state_verified(
                weights_dir, int(c["H"]), arch_id, profiles
            )
            fam = rt.ARCH[arch_id].family
            model = rt.build(arch_id, int(c["H"]), sd0, int(c["seed"]), device=device).to(device)
            with rt.candidate_backend_context(rt.ARCH[arch_id], device, "gru-native"):
                base_name, base_sd, _ = early_stop_base02(
                    model,
                    sd0,
                    torch.from_numpy(xs).to(device),
                    torch.from_numpy(ys).to(device),
                    torch.from_numpy(xv).to(device),
                    yv,
                    seed=int(c["seed"]),
                )
                spa_res = adapt_model_spa(model, fam, base_sd, xs, ys, xv, yv, device=device)
            deployed = spa_res["deployed_state_dict"]
            state_sha = tensor_state_sha(deployed)
            state_path = task_dir / f"arch{arch_id}.pt"
            state_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                dict(
                    state_dict=deployed,
                    stage=stage,
                    slug=c["slug"],
                    H=int(c["H"]),
                    arch=arch_id,
                    base02=base_name,
                    spa_body=spa_res["selected_body"],
                    spa_val_mse=float(spa_res["val_mse"]),
                    tensor_sha256=state_sha,
                ),
                state_path,
            )
            adapted_cache[arch_id] = dict(
                arch=arch_id,
                state_path=state_path,
                state_sha=state_sha,
                state_file_sha=file_sha256(state_path),
                base02=base_name,
                spa_body=spa_res["selected_body"],
                spa_val_mse=float(spa_res["val_mse"]),
                routed_info=spa_res["routed_info"],
                topology_invariant=bool(spa_res["topology_invariant"]),
                checkpoint_path=ckpt_path,
                checkpoint_sha=ckpt_sha,
            )
        cached = adapted_cache[arch_id]
        sealed.append(dict(
            budget=budget,
            status="deployed",
            source_mode=source_mode,
            H=int(c["H"]), K=int(c["K"]),
            feasible=[int(i) for i in feas],
            q_init=int(sel["initial_arch"]),
            q_top=int(sel["consensus_arch"]),
            direct_margin=float(sel["direct_margin"]),
            arch=arch_id,
            **{k: cached[k] for k in (
                "state_path", "state_sha", "state_file_sha", "base02", "spa_body",
                "spa_val_mse", "routed_info", "topology_invariant",
                "checkpoint_path", "checkpoint_sha",
            )},
        ))
    return sealed


def score_task(
    stage: str,
    c: dict,
    sealed: list[dict],
    device: torch.device,
    bitbrains: Path | None,
    access_log: Path | None = None,
) -> list[dict]:
    """Phase 4: open future data only after the decision record is sealed and score it."""
    rows: list[dict] = []
    deployed = [item for item in sealed if item["status"] == "deployed"]
    if not deployed:
        return rows
    for item in deployed:
        state_path = Path(item["state_path"])
        if file_sha256(state_path) != item["state_file_sha"]:
            raise RuntimeError(f"Sealed state hash changed for {stage}/{c['slug']}/{item['budget']}")
    if access_log is not None:
        _access(access_log, "future_open", stage=stage, slug=c["slug"])
    raw_fut = carrier(stage, c, bitbrains, prefix=False, allow_future=True)
    y_fut, valid_fut = truth(c, raw_fut, allow_future=True)
    raw_rows = np.frombuffer(raw_fut, dtype=DTYPE)
    norm = read(PROTO_DIR / "E" / "normalization.json")
    feat_all = causal_features(raw_rows["timestamp"], raw_rows["raw"], norm)
    origins = np.arange(c["T"], c["T"] + c["B"])
    x_fut_t = torch.from_numpy(
        np.stack([feat_all[o - 95: o + 1] for o in origins]).astype(np.float32)[valid_fut]
    ).to(device)
    for item in deployed:
        state_path = Path(item["state_path"])
        if file_sha256(state_path) != item["state_file_sha"]:
            raise RuntimeError(f"Sealed state hash changed for {stage}/{c['slug']}/{item['budget']}")
        payload = torch.load(state_path, map_location="cpu", weights_only=True)
        state = payload["state_dict"]
        if tensor_state_sha(state) != item["state_sha"]:
            raise RuntimeError(f"Sealed state tensor hash changed for {stage}/{c['slug']}/{item['budget']}")
        model = rt.build(int(item["arch"]), int(c["H"]), state, int(c["seed"]), device=device).to(device)
        with rt.candidate_backend_context(rt.ARCH[int(item["arch"])], device, "gru-native"):
            _, _, pred_fut, _, _ = extract_hidden_and_pred(model, x_fut_t)
        m_dict = metrics(pred_fut, y_fut)
        rows.append(dict(
            stage=stage,
            VM=c["VM"],
            slug=c["slug"],
            H=int(c["H"]),
            K=int(c["K"]),
            budget=item["budget"],
            arch=int(item["arch"]),
            q_init=item["q_init"],
            q_top=item["q_top"],
            direct_margin=item["direct_margin"],
            base02_state=item["base02"],
            source_mode=item.get("source_mode", "frozen"),
            spa_body=item["spa_body"],
            topology_invariant=item["topology_invariant"],
            **m_dict,
            status="deployed",
        ))
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["bitbrains", "azure"], default="bitbrains")
    parser.add_argument("--bitbrains", type=Path, help="Path to GWA-T-12 fastStorage.zip (for Bitbrains E)")
    parser.add_argument("--weights-dir", type=Path, help="Directory holding source checkpoints H{H}_A{arch}.pt")
    parser.add_argument("--budgets", choices=list(TIERS), nargs="+", default=list(TIERS))
    parser.add_argument("--tasks", type=int, default=120)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--source-mode", choices=["frozen", "retrained"], default="frozen",
                        help="frozen: use the published checkpoints and frozen RGMS cache; retrained is refused by this entry point")
    parser.add_argument("--output-dir", type=Path, default=WORK / "runs" / "msa_dti")
    parser.add_argument("--seal-dir", type=Path, help="Decision/state seal directory (default: <output-dir>/sealed)")
    parser.add_argument("--decision-only", action="store_true",
                        help="Run preparation, decisions and adaptation only; never open future data")
    parser.add_argument("--allow-azure-logical-fallback", action="store_true",
                        help="Compatibility only: allow a full NPZ container when the split manifest is absent; no file-level isolation")
    parser.add_argument("--verify-fixture", action="store_true", help="Run bundled 3-instance SPA fixture check and exit")
    args = parser.parse_args()

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("--device cuda requested but CUDA is not available")
    if args.verify_fixture:
        return run_spa_fixture(device)

    if args.dataset == "bitbrains" and args.bitbrains is None:
        parser.error("--bitbrains PATH_TO_FASTSTORAGE_ZIP is required when --dataset bitbrains")
    if args.weights_dir is None:
        parser.error("--weights-dir PATH is required for full target instantiation")
    if args.source_mode != "frozen":
        parser.error(
            "retrained source weights cannot be mixed with the frozen RGMS response cache; "
            "run code/train.py paper in a separate retraining workflow and do not use this frozen-cache entry point"
        )
    if not 1 <= args.tasks <= 120:
        parser.error("--tasks must be between 1 and 120")

    frozen = frozen_cache_hashes()
    profiles = load_resource_profiles(DATA_DIR / "budget_resource_profiles.json")
    stage = "E" if args.dataset == "bitbrains" else "azure"
    cohort = cases(stage)[: args.tasks]
    if stage == "azure" and not args.allow_azure_logical_fallback:
        try:
            require_azure_split(cohort)
        except ValueError as exc:
            parser.error(str(exc))
    seal_dir = (args.seal_dir or (args.output_dir / "sealed")).resolve()
    seal_dir.mkdir(parents=True, exist_ok=True)
    access_log = args.output_dir / "access_log.jsonl"
    access_log.parent.mkdir(parents=True, exist_ok=True)
    _access(
        access_log, "run_started", dataset=args.dataset, tasks=len(cohort),
        budgets=list(args.budgets), device=str(device), decision_only=bool(args.decision_only),
        source_mode=args.source_mode, frozen_hashes=frozen,
        azure_split_required=not args.allow_azure_logical_fallback,
    )

    rows: list[dict] = []
    WORK.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="msa-target-", dir=WORK) as tmp:
        tmp_dir = Path(tmp)
        for c in cohort:
            # Phase 1: prefix preparation (the only place a Bitbrains provider CSV is decoded).
            pre_path, pref = prepare_prefix(stage, c, args.bitbrains, tmp_dir)
            _access(access_log, "prefix_verified", stage=stage, slug=c["slug"],
                    sha256=digest(pre_path.read_bytes()))

            # Phase 2: all budget decisions and adaptations, no future access.
            sealed = decide_task(
                stage, c, pref, list(args.budgets), device,
                args.weights_dir, profiles, seal_dir, args.source_mode,
            )
            decision_doc = dict(
                stage=stage, slug=c["slug"], VM=c["VM"], H=int(c["H"]), K=int(c["K"]),
                seed=int(c["seed"]), prefix_sha256=digest(pre_path.read_bytes()),
                source_mode=args.source_mode, frozen_hashes=frozen,
                budgets=[
                    {
                        key: (str(value) if isinstance(value, Path) else value)
                        for key, value in item.items()
                    }
                    for item in sealed
                ],
                decision_time_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            )
            decision_path = seal_dir / stage / c["slug"] / "decision.json"
            decision_sha = _write_json(decision_path, decision_doc)
            _access(
                access_log, "decisions_sealed", stage=stage, slug=c["slug"],
                decision_sha256=decision_sha,
                budgets=[item["budget"] for item in sealed],
                statuses=[item["status"] for item in sealed],
            )
            if args.decision_only:
                print(f"sealed decisions {stage}/{c['slug']}", flush=True)
                continue

            # Phase 3/4: future evaluation is opened only after the seal exists.
            # score_task opens it only when at least one budget was deployed.
            deployed = [item for item in sealed if item["status"] == "deployed"]
            if deployed:
                rows.extend(score_task(stage, c, sealed, device, args.bitbrains, access_log))
            else:
                _access(
                    access_log, "future_skipped", stage=stage, slug=c["slug"],
                    reason="no_deployed_budget",
                    statuses=[item["status"] for item in sealed],
                )
            if file_sha256(decision_path) != decision_sha:
                raise RuntimeError(f"Decision record changed during scoring for {stage}/{c['slug']}")
            _access(access_log, "scored" if deployed else "decision_completed", stage=stage, slug=c["slug"],
                    decision_sha256_after=file_sha256(decision_path))
            print(f"completed {stage}/{c['slug']}", flush=True)

    if args.decision_only:
        summary = dict(
            dataset=args.dataset, tasks=len(cohort), budgets=list(args.budgets),
            decision_only=True, future_opened=False, source_mode=args.source_mode, seal_dir=str(seal_dir),
        )
        _write_json(args.output_dir / "decision_summary.json", summary)
        print(f"Decision-only run sealed {len(cohort)} tasks under {seal_dir}")
        return 0

    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_csv = args.output_dir / f"{args.dataset}_{args.tasks}_msa_dti.csv"
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    _access(access_log, "run_completed", dataset=args.dataset, rows=len(rows), csv=str(out_csv))
    print(f"Wrote {len(rows)} target deployment results to {out_csv.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
