"""R117: Exact frozen R64 instantiation across 7 dev selectors (7x5 cross-coupling) + unified Table 1.

Strictly reuses frozen R58/R59/R62/R63/R64 functions (read-only) with two-phase prefix seal -> physical CUDA future forward.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

for env_name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[env_name] = "1"

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
BASE = ROOT.parent
R01 = BASE / "r01_20261115_0412"
R16 = BASE / "r16_20261116"
R30 = BASE / "r30_20261117"
R49 = BASE / "r49_evidence_20261120"
R58 = BASE / "r58_adapt_20261120"
R59 = BASE / "r59_terminal_update_20261120"
R62 = BASE / "r62_readout_20261121"
R63 = BASE / "r63_causal_level_20261121"
R64 = BASE / "r64_native_channel_20261121"

for p in (R64 / "src", R63 / "src", R62 / "src", R59 / "src", R58 / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

SELECTORS = ("RA", "ZeroStep", "MSA", "FullVal", "NTK", "Pair", "R44")
INST_METHODS = ("base02_early", "orig_full_rows", "external_full_rows", "unrestricted_full", "native_channel")
KEY = ["stage", "VM", "slug", "H", "K", "arch"]


def sha_file(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def atom_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp-{os.getpid()}")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf8")
    tmp.replace(path)


def worst10_exact(win_mse):
    """Exact paper Worst-10% definition: bank rounding max(1, round(0.1 * n))."""
    n = len(win_mse)
    k = max(1, int(round(0.1 * n)))
    return float(np.sort(win_mse)[-k:].mean())


def build_selector_table():
    """Assemble the aligned 720 dev deployment table for all 7 frozen selectors."""
    d49 = pd.read_csv(R49 / "outputs/decisions.csv.gz")
    t16 = pd.read_csv(R16 / "outputs/tables/all_effective_tasks.csv", low_memory=False)
    zsv = t16[t16.method == "Zero-step-validation"][["stage", "slug", "budget", "arch", "MSE", "MAE", "Worst10"]].rename(
        columns={"arch": "ZeroStep", "MSE": "MSEZeroStep", "MAE": "MAEZeroStep", "Worst10": "Worst10ZeroStep"}
    )
    msa = t16[t16.method == "MSA-original"][["stage", "slug", "budget", "arch", "MSE", "MAE", "Worst10"]].rename(
        columns={"arch": "MSA", "MSE": "MSEMSA", "MAE": "MAEMSA", "Worst10": "Worst10MSA"}
    )
    fv = t16[t16.method == "Full-validation"][["stage", "slug", "budget", "arch", "MSE", "MAE", "Worst10"]].rename(
        columns={"arch": "FullVal", "MSE": "MSEFullVal", "MAE": "MAEFullVal", "Worst10": "Worst10FullVal"}
    )
    df = (
        d49[["stage", "VM", "slug", "H", "K", "budget", "normscale",
             "RA", "NTK", "Pair", "R44",
             "MSERA", "MAERA", "Worst10RA", "RArisk",
             "MSENTK", "MAENTK", "Worst10NTK", "NTKrisk",
             "MSEPair", "MAEPair", "Worst10Pair", "Pairrisk",
             "MSER44", "MAER44", "Worst10R44", "R44risk"]]
        .merge(zsv, on=["stage", "slug", "budget"], validate="one_to_one")
        .merge(msa, on=["stage", "slug", "budget"], validate="one_to_one")
        .merge(fv, on=["stage", "slug", "budget"], validate="one_to_one")
    )
    assert len(df) == 720
    for s in ("ZeroStep", "MSA", "FullVal"):
        df[f"{s}risk"] = df[f"MSE{s}"] / df["normscale"]
    return df


def build_instance_list(df):
    rows = []
    seen = set()
    for r in df.itertuples(index=False):
        for s in SELECTORS:
            arch = int(getattr(r, s))
            k = (r.stage, r.VM, r.slug, int(r.H), int(r.K), arch)
            if k not in seen:
                seen.add(k)
                rows.append(dict(zip(KEY, k)))
    inst = pd.DataFrame(rows).sort_values(KEY).reset_index(drop=True)
    return inst


def instance_path(stage, slug, arch, kind):
    return OUT / kind / str(stage) / str(slug) / f"A{int(arch)}"


def run_prefix_worker(index, count):
    import torch
    import states58 as s58
    import states59 as s59
    import readout62 as r62
    import fit62 as f62
    import fit63 as f63
    import route64 as r64
    import heads64 as h64

    s58.science()
    u = s58.u
    norm = s58.jread(s58.CODE / "protocol/E/normalization.json")
    case_map = {}
    for st in ("E", "azure"):
        for c in s58.cases(st):
            case_map[(st, c["slug"])] = c

    causal_pref_df = pd.read_csv(R63 / "outputs/inputs_prefix.csv").set_index(["stage", "slug"])
    inst = pd.read_csv(OUT / "instances.csv")

    # Group assigned instances by (stage, slug) so prefix tensors are loaded once per task
    assigned = inst.iloc[index::count].copy()
    done_rows = []
    t0 = time.perf_counter()

    for (stage, slug), grp in assigned.groupby(["stage", "slug"], sort=True):
        c = case_map[(stage, slug)]
        task = {"stage": stage, "c": c}
        data = r62.prefix_data(task, norm)
        ca = causal_pref_df.loc[(stage, slug)]
        ca_path = (R63 / ca["path"]).resolve()
        assert sha_file(ca_path) == ca["sha256"]
        with np.load(ca_path, allow_pickle=False) as z:
            for fld in ("os", "ov", "ts", "tv"):
                assert np.array_equal(z[fld], data[fld])
            us = z["us"].astype(np.float64)
            uv = z["uval"].astype(np.float64)

        xs_t, xv_t = data["xs"], data["xv"]
        ys_t = torch.as_tensor(data["ys"], device=u.DEVICE)
        ys_np = np.asarray(data["ys"], dtype=np.float64)
        yv_np = np.asarray(data["yv"], dtype=np.float64)
        H = int(c["H"])
        hr = np.arange(H)

        for row in grp.itertuples(index=False):
            arch = int(row.arch)
            meta_file = instance_path(stage, slug, arch, "prefix_meta").with_suffix(".json")
            wt_file = instance_path(stage, slug, arch, "prefix_weights").with_suffix(".npz")
            if meta_file.exists() and wt_file.exists():
                m = json.loads(meta_file.read_text(encoding="utf8"))
                if m.get("wt_sha") == sha_file(wt_file):
                    done_rows.append(m)
                    continue

            t_inst = time.perf_counter()
            original, source_sha = s58.source(H, arch)
            # 1. Exact R59 base02 50-step SGD (lr=0.02), 5 states: b50, b25, b10, bW, a0
            model, snaps = s59.actual_control(c, arch, original, xs_t, ys_t)
            cand_states = {
                "b50": snaps["b50"],
                "b25": snaps["b25"],
                "b10": snaps["b10"],
                "bW": s59.equal_midpoint(original, snaps["b50"]),
                "a0": original,
            }
            order = ("b50", "b25", "b10", "bW", "a0")
            state_mses = []
            for nm in order:
                model.load_state_dict(cand_states[nm], strict=True)
                pred_v = s58.infer(model, xv_t, arch).astype(np.float64)
                state_mses.append(float(np.square(pred_v - yv_np).mean()))
            min_mse = min(state_mses)
            best_idx = next(i for i, v in enumerate(state_mses) if v <= min_mse + 1e-14)
            base_name = order[best_idx]
            base_sd = cand_states[base_name]
            base_state_sha = r62.tensor_hash(base_sd)

            # 2. Extract exact R62 hidden features & original head
            model.load_state_dict(base_sd, strict=True)
            _, hs, ps, W0, b0, _ = r62.extract(model, arch, xs_t)
            _, hv, pv, W1, b1, _ = r62.extract(model, arch, xv_t)
            assert np.array_equal(W0, W1) and np.array_equal(b0, b1)
            hs64, hv64 = hs.astype(np.float64), hv.astype(np.float64)
            ps64, pv64 = ps.astype(np.float64), pv.astype(np.float64)
            W64, b64 = W0.astype(np.float64), b0.astype(np.float64)
            d = hv64.shape[1]

            # 3. Exact R62 response head
            fams62, acts62, W_bank, b_bank, _ = f62.bank_for(hs64, ps64, ys_np, hv64, pv64, W64, b64)
            sc62 = f62.per_horizon(hv64, yv_np, pv64, W64, b64, W_bank, b_bank)
            resp_row = f62.pick(sc62.mean(axis=1), f62.allowed(fams62, f62.MENUS["response"]))
            W_resp = W_bank[resp_row]
            b_resp = b_bank[resp_row]

            orig_aug = f63.augment_head(W0, b0)
            resp_aug = f63.augment_head(W_resp, b_resp)
            teacher_s = ps64 + f63.eval_head(hs64, us, resp_aug - orig_aug)
            teacher_v = pv64 + f63.eval_head(hv64, uv, resp_aug - orig_aug)

            # 4. Exact R63 earlier options bank
            f63_fam, f63_act, f63_theta, _ = f63.proposals(hs64, hv64, teacher_s, teacher_v, ys_np, us, uv, resp_aug)
            f63_scores = f62.per_horizon(
                np.column_stack((hv64, uv)), yv_np, pv64,
                orig_aug[:, :-1], orig_aug[:, -1],
                f63_theta[:, :, :-1], f63_theta[:, :, -1],
            )
            earlier = {"family": f63_fam, "action": f63_act, "theta": f63_theta, "prefix_h": f63_scores}

            # 5. Exact R64 channel routing (low rule, widths 1 & 5)
            family = u.ARCH[arch].family
            low_sc, _, _ = r64.scores(hv, W_resp)
            scale = 0.05 if family == "GRU" else 1.0
            routed_meta = {}
            routed_feats = {}
            for width, feat_col in ((1, 3), (5, 10)):
                valid = r64.possible(model, family, d, feat_col)
                j_star = min(valid, key=lambda j: (low_sc[j], j))
                sd_r, _, _ = r64.rewrite(model, base_sd, family, j_star, feat_col)
                model.load_state_dict(sd_r, strict=True)
                _, r_hs, _, _, _, _ = r62.extract(model, arch, xs_t)
                _, r_hv, r_pv, _, _, _ = r62.extract(model, arch, xv_t)
                bname = f"low{width}"
                routed_meta[bname] = dict(j=int(j_star), width=int(width), feature=int(feat_col), scale=float(scale),
                                          state_sha=r62.tensor_hash(sd_r))
                routed_feats[bname] = (r_hs.astype(np.float64), r_hv.astype(np.float64), r_pv.astype(np.float64))

            # 6. Exact R64 geometric_menus for orig, external, low1, low5
            banks = {}
            for body in ("orig", "external", "low1", "low5"):
                if body in ("orig", "external"):
                    bx_s, bx_v, bx_pv = hs64, hv64, pv64
                    bj, bsc, bw = None, 1.0, 0
                else:
                    bx_s, bx_v, bx_pv = routed_feats[body]
                    bj = routed_meta[body]["j"]
                    bsc = routed_meta[body]["scale"]
                    bw = routed_meta[body]["width"]
                fam, lab, par, sc, _ = h64.geometric_menus(
                    body, bx_s, bx_v, us, uv, ys_np, yv_np,
                    teacher_s, teacher_v, bx_pv, resp_aug, orig_aug, earlier, bj, bsc, bw
                )
                assert np.isfinite(sc).all() and np.isfinite(par).all()
                banks[body] = (fam, lab, par, sc)

            # 7. Select winning body & per-horizon head for each instantiation method
            method_specs = {
                "orig_full_rows": (["orig"], "full", "rows"),
                "external_full_rows": (["external"], "full", "rows"),
                "unrestricted_full": (["orig", "external"], "full", "rows"),
                "native_channel": (["orig", "low1", "low5"], "full", "rows"),
            }
            W_list, b_list, U_list, body_list, pref_mses = [], [], [], [], {}
            # First entry: base02_early (raw base02 head)
            W_list.append(W0.astype(np.float32))
            b_list.append(b0.astype(np.float32))
            U_list.append(np.zeros((H, 4), dtype=np.float32))
            body_list.append("orig")
            pref_mses["base02_early"] = float(min_mse)

            for mname in INST_METHODS[1:]:
                bnames, opt, grain = method_specs[mname]
                selected = []
                for bn in bnames:
                    fam, lab, par, sc = banks[bn]
                    ix = h64.eligible(fam, opt, bn in ("orig", "external"))
                    ids, val = h64.best_heads(ix, sc, grain)
                    selected.append((bn, ids, val))
                best_val = min(x[2] for x in selected)
                win_body, win_ids, win_val = next(x for x in selected if x[2] <= best_val + 1e-14)
                _, _, par, _ = banks[win_body]
                theta = par[win_ids, hr]
                assert win_body == "external" or not np.any(theta[:, d:-1])
                W_list.append(theta[:, :d].astype(np.float32))
                b_list.append(theta[:, -1].astype(np.float32))
                U_list.append(theta[:, d:-1].astype(np.float32))
                body_list.append(win_body)
                pref_mses[mname] = float(win_val)

            wt_file.parent.mkdir(parents=True, exist_ok=True)
            tmp_wt = wt_file.with_name(wt_file.name + f".tmp-{os.getpid()}.npz")
            np.savez_compressed(
                tmp_wt,
                W=np.stack(W_list),
                b=np.stack(b_list),
                U=np.stack(U_list),
                methods=np.array(INST_METHODS),
                bodies=np.array(body_list),
            )
            tmp_wt.replace(wt_file)

            rec = dict(
                stage=stage, VM=row.VM, slug=slug, H=H, K=int(row.K), arch=arch,
                family=family, base_name=base_name, base_state_sha=base_state_sha,
                source_sha=source_sha, routed=routed_meta,
                bodies=dict(zip(INST_METHODS, body_list)),
                prefix_mses=pref_mses,
                wt_rel=str(wt_file.relative_to(ROOT)),
                wt_sha=sha_file(wt_file),
                prefix_seconds=time.perf_counter() - t_inst,
            )
            atom_json(meta_file, rec)
            done_rows.append(rec)

        if len(done_rows) % 40 < len(grp):
            print(f"[prefix gpu_idx={index}] done {len(done_rows)}/{len(assigned)} elapsed={time.perf_counter()-t0:.1f}s", flush=True)

    atom_json(OUT / f"prefix_part_{index}.json", dict(index=index, count=count, n=len(done_rows), seconds=time.perf_counter() - t0))
    print(f"[prefix gpu_idx={index}] FINISHED {len(done_rows)} in {time.perf_counter()-t0:.1f}s", flush=True)


def seal_prefix():
    inst = pd.read_csv(OUT / "instances.csv")
    records = []
    wt_hashes = {}
    for row in inst.itertuples(index=False):
        mf = instance_path(row.stage, row.slug, row.arch, "prefix_meta").with_suffix(".json")
        assert mf.exists(), f"Missing {mf}"
        rec = json.loads(mf.read_text(encoding="utf8"))
        wf = ROOT / rec["wt_rel"]
        assert sha_file(wf) == rec["wt_sha"]
        wt_hashes[rec["wt_rel"]] = rec["wt_sha"]
        records.append(rec)
    assert len(records) == len(inst)
    atom_json(OUT / "prefix_weights_sha256.json", wt_hashes)
    seal = dict(
        utc=datetime.now(timezone.utc).isoformat(),
        instances=len(records),
        protocol_sha=sha_file(ROOT / "protocol.md"),
        script_sha=sha_file(Path(__file__)),
        instances_sha=sha_file(OUT / "instances.csv"),
        weights_manifest_sha=sha_file(OUT / "prefix_weights_sha256.json"),
        future_seen=False,
    )
    atom_json(OUT / "prefix_seal.json", seal)
    print("R117 PREFIX SEALED", len(records), sha_file(OUT / "prefix_seal.json"), flush=True)


def run_future_worker(index, count):
    assert (OUT / "prefix_seal.json").exists(), "Must seal prefix before future evaluation!"
    import torch
    import states58 as s58
    import states59 as s59
    import readout62 as r62
    import route64 as r64

    s58.science()
    u = s58.u
    norm = s58.jread(s58.CODE / "protocol/E/normalization.json")
    case_map = {}
    for st in ("E", "azure"):
        for c in s58.cases(st):
            case_map[(st, c["slug"])] = c

    causal_fut_df = pd.read_csv(R63 / "outputs/inputs_dev.csv").set_index(["stage", "slug"])
    inst = pd.read_csv(OUT / "instances.csv")
    assigned = inst.iloc[index::count].copy()

    out_rows = []
    t0 = time.perf_counter()

    for (stage, slug), grp in assigned.groupby(["stage", "slug"], sort=True):
        c = case_map[(stage, slug)]
        task = {"stage": stage, "c": c}
        # Load prefix support ONLY to deterministically reconstruct base_sd (verified against base_state_sha!)
        pdata = r62.prefix_data(task, norm)
        xs_t = pdata["xs"]
        ys_t = torch.as_tensor(pdata["ys"], device=u.DEVICE)
        xf_all, valid, yf = s58.future_inputs(task, norm)
        xf = xf_all[valid]
        ca = causal_fut_df.loc[(stage, slug)]
        ca_path = (R63 / ca["path"]).resolve()
        assert sha_file(ca_path) == ca["sha256"]
        with np.load(ca_path, allow_pickle=False) as z:
            uf = z["uf"].astype(np.float64)
        assert len(uf) == len(yf) == int(valid.sum())
        H = int(c["H"])

        for row in grp.itertuples(index=False):
            arch = int(row.arch)
            rec = json.loads(instance_path(stage, slug, arch, "prefix_meta").with_suffix(".json").read_text(encoding="utf8"))
            wf = ROOT / rec["wt_rel"]
            assert sha_file(wf) == rec["wt_sha"]
            with np.load(wf, allow_pickle=False) as z:
                W_arr = z["W"]
                b_arr = z["b"]
                U_arr = z["U"]
                bodies = [str(x) for x in z["bodies"]]

            # Reconstruct exact base_sd and verify SHA
            original, source_sha = s58.source(H, arch)
            assert source_sha == rec["source_sha"]
            model, snaps = s59.actual_control(c, arch, original, xs_t, ys_t)
            bname = rec["base_name"]
            if bname == "a0":
                base_sd = original
            elif bname == "bW":
                base_sd = s59.equal_midpoint(original, snaps["b50"])
            else:
                base_sd = snaps[bname]
            assert r62.tensor_hash(base_sd) == rec["base_state_sha"], f"base_sd mismatch on {stage}/{slug}/A{arch}"

            # Build needed backbone states lazily and verify SHA
            needed_bodies = sorted(set(bodies))
            body_sds = {}
            family = u.ARCH[arch].family
            for bn in needed_bodies:
                if bn in ("orig", "external"):
                    body_sds[bn] = base_sd
                else:
                    rm = rec["routed"][bn]
                    sd_r, _, _ = r64.rewrite(model, base_sd, family, int(rm["j"]), int(rm["feature"]))
                    assert r62.tensor_hash(sd_r) == rm["state_sha"], f"routed mismatch {bn}"
                    body_sds[bn] = sd_r

            # Physical PyTorch forward for each instantiation method
            head_name, head_mod = r62.head_ref(model)
            for mi, mname in enumerate(INST_METHODS):
                bn = bodies[mi]
                sd = {k: v.clone() for k, v in body_sds[bn].items()}
                sd[head_name + ".weight"] = torch.as_tensor(W_arr[mi], dtype=sd[head_name + ".weight"].dtype)
                sd[head_name + ".bias"] = torch.as_tensor(b_arr[mi], dtype=sd[head_name + ".bias"].dtype)
                model.load_state_dict(sd, strict=True)
                pred = s58.infer(model, xf, arch).astype(np.float64)
                if bn == "external":
                    pred = pred + uf @ U_arr[mi].astype(np.float64).T
                else:
                    assert not np.any(U_arr[mi])
                err = pred - yf
                win_mse = np.square(err).mean(axis=1)
                mse = float(win_mse.mean())
                mae = float(np.abs(err).mean())
                w10 = worst10_exact(win_mse)
                out_rows.append(dict(
                    stage=stage, VM=row.VM, slug=slug, H=H, K=int(row.K), arch=arch,
                    inst_method=mname, body=bn, n_valid=int(len(yf)),
                    MSE=mse, MAE=mae, Worst10=w10,
                ))

        if len(out_rows) % (40 * len(INST_METHODS)) < len(grp) * len(INST_METHODS):
            print(f"[future gpu_idx={index}] done {len(out_rows)//len(INST_METHODS)}/{len(assigned)} elapsed={time.perf_counter()-t0:.1f}s", flush=True)

    part_df = pd.DataFrame(out_rows)
    part_path = OUT / f"future_part_{index}.csv.gz"
    part_df.to_csv(part_path, index=False)
    print(f"[future gpu_idx={index}] FINISHED {len(part_df)} rows in {time.perf_counter()-t0:.1f}s", flush=True)


def center_bootstrap_ci(df_center, col_new, col_ref, n_boot=4000, seed=20261123):
    """Stratified by platform (E, azure), paired center-level bootstrap 95% CI for relative risk reduction (%)."""
    rng = np.random.default_rng(seed)
    e_df = df_center.loc["E"]
    a_df = df_center.loc["azure"]
    ne, na = len(e_df), len(a_df)
    e_new, e_ref = e_df[col_new].to_numpy(), e_df[col_ref].to_numpy()
    a_new, a_ref = a_df[col_new].to_numpy(), a_df[col_ref].to_numpy()
    ie = rng.integers(0, ne, size=(n_boot, ne))
    ia = rng.integers(0, na, size=(n_boot, na))
    m_new = 0.5 * (e_new[ie].mean(axis=1) + a_new[ia].mean(axis=1))
    m_ref = 0.5 * (e_ref[ie].mean(axis=1) + a_ref[ia].mean(axis=1))
    gains = 100.0 * (1.0 - m_new / m_ref)
    lo, hi = np.percentile(gains, [2.5, 97.5])
    return float(lo), float(hi)


def paired_summary(ev, col_new, col_ref):
    """Dev platform-equalized center-mean risk reduction, dejump (removing best center), and 95% CIs."""
    if col_new == col_ref:
        c = ev.groupby(["stage", "VM"])[[col_new]].mean()
        m_val = float(c.groupby(level=0)[col_new].mean().mean())
        return dict(
            mean_new=m_val, mean_ref=m_val, gain_pct=0.0, ci_lo=0.0, ci_hi=0.0,
            peak_stage="none", peak_VM="none",
            dejump_pct=0.0, dejump_ci_lo=0.0, dejump_ci_hi=0.0,
            E_gain_pct=0.0, azure_gain_pct=0.0, center_wins=0, center_losses=0,
        )
    c = ev.groupby(["stage", "VM"])[[col_new, col_ref]].mean()
    m_new = float(c.groupby(level=0)[col_new].mean().mean())
    m_ref = float(c.groupby(level=0)[col_ref].mean().mean())
    gain = 100.0 * (1.0 - m_new / m_ref)
    ci_lo, ci_hi = center_bootstrap_ci(c, col_new, col_ref)
    # Remove single center with largest benefit (ref - new)
    diff = c[col_ref] - c[col_new]
    peak = diff.idxmax()
    c_drop = c.drop(index=[peak])
    dm_new = float(c_drop.groupby(level=0)[col_new].mean().mean())
    dm_ref = float(c_drop.groupby(level=0)[col_ref].mean().mean())
    dgain = 100.0 * (1.0 - dm_new / dm_ref)
    dci_lo, dci_hi = center_bootstrap_ci(c_drop, col_new, col_ref)
    # Per-platform
    e_gain = 100.0 * (1.0 - float(c.loc["E", col_new].mean()) / float(c.loc["E", col_ref].mean()))
    a_gain = 100.0 * (1.0 - float(c.loc["azure", col_new].mean()) / float(c.loc["azure", col_ref].mean()))
    wins = int((diff > 1e-12).sum())
    losses = int((diff < -1e-12).sum())
    return dict(
        mean_new=m_new, mean_ref=m_ref, gain_pct=gain, ci_lo=ci_lo, ci_hi=ci_hi,
        peak_stage=peak[0], peak_VM=peak[1],
        dejump_pct=dgain, dejump_ci_lo=dci_lo, dejump_ci_hi=dci_hi,
        E_gain_pct=e_gain, azure_gain_pct=a_gain,
        center_wins=wins, center_losses=losses,
    )


def evaluate_all(n_parts):
    parts = [pd.read_csv(OUT / f"future_part_{i}.csv.gz") for i in range(n_parts)]
    fut = pd.concat(parts, ignore_index=True)
    inst = pd.read_csv(OUT / "instances.csv")
    assert len(fut) == len(inst) * len(INST_METHODS)
    assert not fut.duplicated(KEY + ["inst_method"]).any()
    fut.to_csv(OUT / "instance_future_metrics.csv.gz", index=False)

    # Bit-exact verification against R64 sealed dev results for ALL 720 R44 dev deployments (408 unique instances)
    sel_df = build_selector_table()
    r64_ev = pd.read_csv(R64 / "outputs/eval_dev/physical_events.csv.gz")
    r64_m = r64_ev[["stage", "slug", "budget", "arch", "native_channel", "orig_full_rows", "external_full_rows", "unrestricted_full"]].merge(
        sel_df[["stage", "slug", "budget", "normscale"]], on=["stage", "slug", "budget"], validate="one_to_one"
    )
    piv_mse = fut.pivot(index=["stage", "slug", "arch"], columns="inst_method", values="MSE").reset_index()
    chk = r64_m.merge(piv_mse, on=["stage", "slug", "arch"], validate="many_to_one", suffixes=("_r64", "_r117"))
    assert len(chk) == 720
    audit = {}
    for col in ("native_channel", "orig_full_rows", "external_full_rows", "unrestricted_full"):
        diff = np.abs(chk[col + "_r117"] / chk["normscale"] - chk[col + "_r64"])
        audit[col] = dict(rows=len(chk), max_abs_risk_diff=float(diff.max()), mean_abs_risk_diff=float(diff.mean()))
        assert float(diff.max()) < 1e-4, f"Audit failed for {col}: {diff.max()}"
    atom_json(OUT / "r64_alignment_audit.json", audit)
    print("R64 720-DEPLOYMENT ALIGNMENT AUDIT PASS:", json.dumps(audit), flush=True)

    # Build 720-row deployment table for all 7 selectors x (U50 + 5 inst methods) + standalone_cpu
    # Attach standalone_cpu MSE & risk from R64 direct_load_control
    scpu = pd.read_csv(R64 / "outputs/direct_load_control/dev_events.csv.gz")[["stage", "slug", "budget", "standalone_cpu"]]
    sel_df = sel_df.merge(scpu, on=["stage", "slug", "budget"], validate="one_to_one")
    sel_df["MSE_standalone_cpu"] = sel_df["standalone_cpu"] * sel_df["normscale"]

    fut_idx = fut.set_index(["stage", "slug", "arch", "inst_method"])
    ev = sel_df[["stage", "VM", "slug", "H", "K", "budget", "normscale", "standalone_cpu", "MSE_standalone_cpu"]].copy()

    for s in SELECTORS:
        ev[f"{s}__U50"] = sel_df[f"{s}risk"].to_numpy()
        ev[f"MSE_{s}__U50"] = sel_df[f"MSE{s}"].to_numpy()
        ev[f"MAE_{s}__U50"] = sel_df[f"MAE{s}"].to_numpy()
        ev[f"Worst10_{s}__U50"] = sel_df[f"Worst10{s}"].to_numpy()
        for m in INST_METHODS:
            keys = list(zip(sel_df["stage"], sel_df["slug"], sel_df[s].astype(int), [m] * len(sel_df)))
            sub = fut_idx.loc[keys]
            ev[f"MSE_{s}__{m}"] = sub["MSE"].to_numpy()
            ev[f"MAE_{s}__{m}"] = sub["MAE"].to_numpy()
            ev[f"Worst10_{s}__{m}"] = sub["Worst10"].to_numpy()
            ev[f"{s}__{m}"] = sub["MSE"].to_numpy() / sel_df["normscale"].to_numpy()

    ev.to_csv(OUT / "cross_events_720.csv.gz", index=False)

    # 1. Cross-matrix risk summary (7 selectors x 6 instantiations)
    all_inst = ("U50",) + INST_METHODS
    mat_rows = []
    for s in SELECTORS:
        for m in all_inst:
            col = f"{s}__{m}"
            c = ev.groupby(["stage", "VM"])[col].mean()
            dev_r = float(c.groupby(level=0).mean().mean())
            e_r = float(c.loc["E"].mean())
            a_r = float(c.loc["azure"].mean())
            vs_ra = paired_summary(ev, col, "RA__U50")
            vs_cpu = paired_summary(ev, col, "standalone_cpu")
            mat_rows.append(dict(
                selector=s, instantiation=m, dev_risk=dev_r, E_risk=e_r, azure_risk=a_r,
                gain_vs_RA_U50_pct=vs_ra["gain_pct"], dejump_vs_RA_U50_pct=vs_ra["dejump_pct"],
                gain_vs_standalone_cpu_pct=vs_cpu["gain_pct"], dejump_vs_standalone_cpu_pct=vs_cpu["dejump_pct"],
            ))
    mat_df = pd.DataFrame(mat_rows)
    mat_df.to_csv(OUT / "cross_matrix_risk.csv", index=False)

    # 2. Key paired comparisons
    comp_rows = []
    # (a) R44+R64 vs every other selector + R64
    for s in SELECTORS:
        if s == "R44":
            continue
        res = paired_summary(ev, "R44__native_channel", f"{s}__native_channel")
        comp_rows.append(dict(group="M1_under_R64", new="R44+R64", ref=f"{s}+R64", **res))
        res_u = paired_summary(ev, "R44__U50", f"{s}__U50")
        comp_rows.append(dict(group="M1_under_U50", new="R44+U50", ref=f"{s}+U50", **res_u))
    # (b) For every selector S: S+R64 vs S+U50, S+base02_early, S+orig_full_rows, S+unrestricted_full, standalone_cpu
    for s in SELECTORS:
        for ref_m in ("U50", "base02_early", "orig_full_rows", "external_full_rows", "unrestricted_full"):
            res = paired_summary(ev, f"{s}__native_channel", f"{s}__{ref_m}")
            comp_rows.append(dict(group="M2_across_selectors", new=f"{s}+R64", ref=f"{s}+{ref_m}", **res))
        res_c = paired_summary(ev, f"{s}__native_channel", "standalone_cpu")
        comp_rows.append(dict(group="M2_vs_standalone_cpu", new=f"{s}+R64", ref="standalone_cpu", **res_c))
    # (c) End-to-end R44+R64 vs key baselines
    for ref_col, ref_name in [
        ("RA__U50", "RA-direct+U50"), ("ZeroStep__U50", "Zero-step-val+U50"),
        ("MSA__U50", "MSA-original+U50"), ("FullVal__U50", "Full-val+U50"),
        ("NTK__U50", "NTK-P+U50"), ("Pair__U50", "PairKNN+U50"),
        ("R44__U50", "R44+U50"), ("standalone_cpu", "standalone_cpu"),
    ]:
        res = paired_summary(ev, "R44__native_channel", ref_col)
        comp_rows.append(dict(group="EndToEnd_R44_R64", new="R44+R64", ref=ref_name, **res))
    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(OUT / "cross_comparisons.csv", index=False)

    # 3. Unified Paper Table 1 (4 raw metrics: MSE, MAE, Worst-10%, CVaR-10% by platform & budget)
    native16 = pd.read_csv(R16 / "outputs/tables/paper_native_metrics.csv", float_precision="round_trip")
    ext_methods = [
        ("PT-FT", "PT-FT"),
        ("MeDeT-native-MAML", "MeDeT-native-MAML"),
        ("T-NAS-style", "T-NAS-style"),
        ("H-Meta-NAS-shared", "H-Meta-NAS-shared"),
        ("IBFS-style", "IBFS-style"),
        ("PAVE-formula", "PAVE-formula"),
        ("TEMPLATE-paper-ext", "TEMPLATE-paper-ext"),
        ("LEAD-full-NTK", "LEAD-full-NTK"),
        ("ITM-style-500", "ITM-style-500"),
        ("RA-direct", "Reuse-Aware (RA-direct)"),
        ("MSA-original", "Original MSA-DTI"),
        ("Full-validation", "Full-validation (U50)"),
    ]
    t1_rows = []
    for stage in ("E", "azure"):
        for budget in ("tight", "medium", "loose"):
            for raw_m, label in ext_methods:
                sub = native16[(native16.stage == stage) & (native16.budget == budget) & (native16.method == raw_m)]
                if len(sub) == 1:
                    r = sub.iloc[0]
                    ok = int(r.feasible_tasks) == 120
                    t1_rows.append(dict(
                        stage=stage, budget=budget, method=label, feasible=int(r.feasible_tasks),
                        MSE=float(r.MSE) if ok else np.nan, MAE=float(r.MAE) if ok else np.nan,
                        Worst10=float(r.Worst10) if ok else np.nan, CVaR10=float(r.CVaR10) if ok else np.nan,
                    ))
            # Add our new methods from ev (exact paper aggregation: mean over 120 tasks, CVaR10 = mean of worst 12 task MSEs)
            g = ev[(ev.stage == stage) & (ev.budget == budget)]
            assert len(g) == 120
            for col_tag, label in [
                ("ZeroStep__U50", "Zero-step-val (U50)"),
                ("NTK__U50", "NTK-P (U50)"),
                ("Pair__U50", "PairKNN (U50)"),
                ("R44__U50", "R44 + U50 (M1 only)"),
                ("RA__native_channel", "RA-direct + R64"),
                ("ZeroStep__native_channel", "Zero-step-val + R64"),
                ("MSA__native_channel", "Original MSA-DTI + R64"),
                ("FullVal__native_channel", "Full-validation + R64"),
                ("NTK__native_channel", "NTK-P + R64"),
                ("Pair__native_channel", "PairKNN + R64"),
                ("R44__orig_full_rows", "R44 + OrigBackbone (SameMenu)"),
                ("R44__external_full_rows", "R44 + ExternalCPU (Bypass)"),
                ("R44__native_channel", "R44 + R64 (Proposed Full)"),
            ]:
                mses = g[f"MSE_{col_tag}"].to_numpy()
                maes = g[f"MAE_{col_tag}"].to_numpy()
                w10s = g[f"Worst10_{col_tag}"].to_numpy()
                cvar10 = float(np.sort(mses)[-12:].mean())
                t1_rows.append(dict(
                    stage=stage, budget=budget, method=label, feasible=120,
                    MSE=float(mses.mean()), MAE=float(maes.mean()),
                    Worst10=float(w10s.mean()), CVaR10=cvar10,
                ))
    t1_df = pd.DataFrame(t1_rows)
    t1_df.to_csv(OUT / "unified_paper_table1.csv", index=False)

    # Emit compact summary JSON for fast reading
    summary = dict(
        instances=len(inst),
        deployments=len(ev),
        r64_audit=audit,
        matrix=mat_rows,
        key_comparisons=comp_rows,
    )
    atom_json(OUT / "summary117.json", summary)
    print("R117 EVALUATION COMPLETE", sha_file(OUT / "summary117.json"), flush=True)


def run_fleet(phase, gpus):
    procs = []
    for idx, gpu in enumerate(gpus):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
        log = (OUT / f"{phase}_w{idx}_gpu{gpu}.log").open("w", encoding="utf8")
        p = subprocess.Popen(
            [sys.executable, "-B", __file__, phase + "_worker", "--index", str(idx), "--count", str(len(gpus))],
            env=env, stdout=log, stderr=subprocess.STDOUT,
        )
        procs.append((p, log, gpu))
    for p, log, gpu in procs:
        rc = p.wait()
        log.close()
        assert rc == 0, f"{phase} worker gpu={gpu} failed with rc={rc}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prepare", "prefix_fleet", "prefix_worker", "seal", "future_fleet", "future_worker", "evaluate", "all"])
    ap.add_argument("--index", type=int, default=0)
    ap.add_argument("--count", type=int, default=4)
    ap.add_argument("--gpus", default="0,1,2,3")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    gpus = [int(x) for x in args.gpus.split(",")]

    if args.cmd == "prepare":
        df = build_selector_table()
        inst = build_instance_list(df)
        inst.to_csv(OUT / "instances.csv", index=False)
        print("PREPARED instances:", len(inst), flush=True)
    elif args.cmd == "prefix_worker":
        run_prefix_worker(args.index, args.count)
    elif args.cmd == "prefix_fleet":
        run_fleet("prefix", gpus)
    elif args.cmd == "seal":
        seal_prefix()
    elif args.cmd == "future_worker":
        run_future_worker(args.index, args.count)
    elif args.cmd == "future_fleet":
        run_fleet("future", gpus)
    elif args.cmd == "evaluate":
        evaluate_all(args.count)
    elif args.cmd == "all":
        t0 = time.perf_counter()
        df = build_selector_table()
        inst = build_instance_list(df)
        inst.to_csv(OUT / "instances.csv", index=False)
        print("PREPARED instances:", len(inst), flush=True)
        run_fleet("prefix", gpus)
        seal_prefix()
        run_fleet("future", gpus)
        evaluate_all(len(gpus))
        print(f"ALL R117 DONE in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
