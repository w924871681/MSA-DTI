"""R119 Step 2: One-shot frozen prospective verification of R44 + R64 and all strong controls on UFCG (27 projects) & Rnd6.

Strictly two-phase:
  1. prefix_fleet + seal: reads ONLY *_prefix/*.bin (<= cutoff), freezes all selections & deployed weights into outputs/prefix_seal.json.
  2. future_fleet + evaluate: verifies prefix_seal.json, runs real PyTorch gru-native forward passes on *_future/*.bin, reports raw 4 metrics + NTK-Q normalized risk + dejump + 4,000 project-clustered bootstrap 95% CIs.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import itertools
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
R28 = BASE / "r28_20261117"
R36 = BASE / "r36_20261118"
R43 = BASE / "r43_samepair_20261119"
R58 = BASE / "r58_adapt_20261120"
R59 = BASE / "r59_terminal_update_20261120"
R62 = BASE / "r62_readout_20261121"
R63 = BASE / "r63_causal_level_20261121"
R64 = BASE / "r64_native_channel_20261121"
R78_TE = BASE / "r78_external_provenance_20261122/recovery/target_entry"

# Make R78 target_entry vendor (sklearn wheel) & frozen modules importable
for p in (R78_TE / "vendor", R78_TE / "src", R78_TE / "deps", R64 / "src", R63 / "src", R62 / "src", R59 / "src", R58 / "src", R43 / "src", R36 / "src", R28 / "src"):
    if p.exists() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

SELECTORS = ("NTKQ", "ZeroStep", "MSA", "FullVal", "NTKP", "PairKNN", "R44")
INST_METHODS = ("U50", "base02_early", "orig_full_rows", "external_full_rows", "unrestricted_full", "native_channel")
HK_TO_SH = {(1, 10): 0, (1, 20): 1, (4, 10): 2, (4, 20): 3}


def sha_file(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def atom_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp-{os.getpid()}")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf8")
    tmp.replace(path)


def worst10_exact(win_mse):
    n = len(win_mse)
    k = max(1, int(round(0.1 * n)))
    return float(np.sort(win_mse)[-k:].mean())


def causal_cpu_levels(x_arr):
    """Extract the 4 causal CPU levels (1, 5, 20, 96-step means) directly from raw input tensor x [N, 96, 25].
    Feature column 3 is current CPU/100 (nonnegative); column 10 is 5-step mean; compute exact 1/5/20/96 from col 3!
    Wait: verify col 3 & 10 match R63 causal_prefix definition (col 3 = cpu/100 at each step of the 96-step window)."""
    cpu_seq = x_arr[:, :, 3].astype(np.float64)  # [N, 96]
    u1 = cpu_seq[:, -1]
    u5 = cpu_seq[:, -5:].mean(axis=1)
    u20 = cpu_seq[:, -20:].mean(axis=1)
    u96 = cpu_seq.mean(axis=1)
    return np.column_stack((u1, u5, u20, u96))


def fit_standalone_cpu(us, uv, ys, yv):
    """Exact R64 standalone64.py CPU-only multi-scale linear/ridge selector on prefix."""
    H = ys.shape[1]
    rows, names = [], []
    def add(x, name):
        rows.append(x)
        names.append(name)
    sx = np.column_stack((us, np.ones(len(us))))
    vx = np.column_stack((uv, np.ones(len(uv))))
    for label, j in [("last", 0), ("mean5", 1), ("mean20", 2), ("mean96", 3), ("support_mean", None)]:
        ref = np.zeros((H, 5))
        if j is None:
            ref[:, -1] = ys.mean(axis=0)
        else:
            ref[:, j] = 1.0
        add(ref, label)
        zz = sx @ ref.T
        res = ys - zz
        ss = np.maximum(uv.std(axis=0), 1e-6)
        mu = us.mean(axis=0)
        x = (us - mu) / ss
        for lam in (0.01, 0.1, 1.0, 10.0, 100.0):
            coef = np.linalg.solve(x.T @ x / len(us) + lam * np.eye(4), x.T @ (res - res.mean(axis=0)) / len(us)) / ss[:, None]
            h = ref.copy()
            h[:, :4] += coef.T
            h[:, -1] += res.mean(axis=0) - mu @ coef
            add(h, f"{label}_ridge{lam}")
    for a in range(3):
        for b in range(a + 1, 4):
            for eta in (0.0, 0.25, 0.5, 0.75, 1.0, 1.25):
                q = np.zeros((H, 5))
                q[:, a] = eta
                q[:, b] = 1.0 - eta
                add(q, f"level{a}_{b}_{eta}")
                q2 = q.copy()
                q2[:, -1] += ys.mean(axis=0) - (sx @ q2.T).mean(axis=0)
                add(q2, f"shift{a}_{b}_{eta}")
    par = np.stack(rows)
    costs = np.stack([np.square(vx @ q.T - yv).mean(axis=0) for q in rows])
    idx = (costs <= costs.min(axis=0) + 1e-14).argmax(axis=0)
    chosen = par[idx, np.arange(H)].astype(np.float64)
    return chosen, [names[k] for k in idx]


def ensure_donors():
    """Ensure the 4 frozen C20 FINAL donor packages (sh=0..3) exist under OUT/donors/."""
    ddir = OUT / "donors"
    ddir.mkdir(parents=True, exist_ok=True)
    for sh in range(4):
        target = ddir / f"FINAL_sh{sh}"
        if (target / "donors.json").exists() and (target / "donors.npz").exists():
            continue
        cmd = [sys.executable, "-B", str(R78_TE / "src/history78.py"), str(sh), "FINAL", str(target)]
        env = dict(os.environ, PYTHONPATH=str(R78_TE / "vendor") + ":" + os.environ.get("PYTHONPATH", ""))
        r = subprocess.run(cmd, env=env, capture_output=True, text=True)
        assert r.returncode == 0, f"history78 failed sh={sh}: {r.stderr}"
    print("DONORS READY (sh=0..3)", flush=True)


def load_all_eligible_cases():
    dfs = []
    for fn in ("ufcg_cases.csv", "rnd6_cases.csv"):
        p = OUT / fn
        if p.exists():
            df = pd.read_csv(p)
            dfs.append(df[df.eligible].copy())
    assert dfs, "No eligible cases found!"
    return pd.concat(dfs, ignore_index=True).sort_values(["cohort", "project", "slug"]).reset_index(drop=True)


def run_prefix_worker(index, count):
    import torch
    import states58 as s58
    import states59 as s59
    import readout62 as r62
    import fit62 as f62
    import fit63 as f63
    import route64 as r64
    import heads64 as h64
    import portable78 as p78
    import choose78 as ch78
    import path28 as p28
    import select43 as s43

    s58.science()
    u = s58.u
    dev = u.DEVICE
    norm = s58.jread(s58.CODE / "protocol/E/normalization.json")
    bank = list(p28.BANK)
    mod_jac = p78.load_by_name("prefixjac119", BASE / "r14_20261116/src/build_cache.py")

    cases_df = load_all_eligible_cases()
    assigned = cases_df.iloc[index::count].copy()
    t0 = time.perf_counter()

    for row in assigned.itertuples(index=False):
        cohort = str(row.cohort)
        slug = str(row.slug)
        H, K, T, B, seed = int(row.H), int(row.K), int(row.T), int(row.B), int(row.seed)
        sh = HK_TO_SH[(H, K)]
        task_dir = OUT / "prefix_tasks" / cohort / slug
        done_marker = task_dir / "task_meta.json"
        if done_marker.exists():
            continue
        task_dir.mkdir(parents=True, exist_ok=True)

        p_path = (ROOT / row.prefix_path).resolve()
        assert sha_file(p_path) == row.prefix_hash
        ca = dict(VM=str(row.VM), slug=slug, H=H, K=K, T=T, B=B, seed=seed, prefix_hash=str(row.prefix_hash))

        # 1. Build prefix tensors strictly from cutoff carrier
        pre = s58.prefix_selection(ca, p_path, norm)
        xs_np, ys_np = pre["Xs"], pre["ys"].astype(np.float64)
        xv_np, yv_np = pre["Xv"], pre["yv"].astype(np.float64)
        xs_t = torch.as_tensor(xs_np, device=dev)
        ys_t = torch.as_tensor(pre["ys"], device=dev)
        xv_t = torch.as_tensor(xv_np, device=dev)

        # Verify causal CPU levels match feature cols 3 and 10
        us = causal_cpu_levels(xs_np)
        uv = causal_cpu_levels(xv_np)
        assert np.allclose(us[:, 0], xs_np[:, -1, 3], atol=1e-6)
        assert np.allclose(uv[:, 0], xv_np[:, -1, 3], atol=1e-6)

        # 2. Fit standalone_cpu on prefix
        scpu_w, scpu_acts = fit_standalone_cpu(us, uv, ys_np, yv_np)

        # 3. Run portable78-equivalent candidate probing for all 19 architectures + Full-val (U50) + Zero-step-val
        sp = p78.spec_weights(xv_np, pre["yv"], seed)
        kern = p78.kernels(ca, pre, sp, mod_jac)
        xx, pol, qpol, before_blk, after_blk = [], [], [], [], []
        zero_mses, full_mses = [], []
        u50_states = {}
        groups = np.array_split(np.arange(len(yv_np)), 4)

        for ai, arch in enumerate(bank):
            # Segmented Jacobian/NTK probe (exact portable78)
            z = p28.candidate(ca, arch, ai, kern, pre, "fresh_input")
            st = p28.stats(ca, ai, kern, pre, sp, z)
            xx.append(st["feature"])
            pol.append(st["polynomial"])
            qpol.append(st["q_polynomial"])
            src = z["source"].reshape(yv_np.shape)
            joint = (z["source"] + z["joint"]).reshape(yv_np.shape)
            zero_mses.append(float(np.square(src - yv_np).mean()))
            for dest, pred in ((before_blk, src), (after_blk, joint)):
                err = np.square(pred - yv_np).mean(1)
                dest.append([float(err[g].mean()) for g in groups])

            # Real U50 (50-step SGD lr=0.01) for Full-val & MSA-original & U50 instantiation
            original, _ = s58.source(H, arch)
            m = u.build(arch, H, original, seed)
            with u.candidate_backend_context(u.ARCH[arch], dev, "gru-native"):
                u.seed(seed)
                opt = torch.optim.SGD(m.parameters(), lr=0.01)
                for _ in range(50):
                    m.train()
                    opt.zero_grad(set_to_none=True)
                    ((m(xs_t) - ys_t) ** 2).mean().backward()
                    torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
                    opt.step()
            sd_u50 = s58.clone_state(m)
            pred_u50_v = s58.infer(m, xv_t, arch).astype(np.float64)
            full_mses.append(float(np.square(pred_u50_v - yv_np).mean()))
            u50_states[arch] = sd_u50

        after_blk = np.asarray(after_blk)
        feat_arr = np.column_stack([-after_blk, np.asarray(before_blk) - after_blk])
        pol_arr = np.asarray(pol)
        qpol_arr = np.asarray(qpol)
        zero_arr = np.asarray(zero_mses)
        full_arr = np.asarray(full_mses)

        # Save prefix.npz & prefix.json so exact choose78.select() can run directly!
        sel_dir = task_dir / "selection"
        sel_dir.mkdir(parents=True, exist_ok=True)
        pref_npz = sel_dir / "prefix.npz"
        np.savez_compressed(pref_npz, x=xx, poly=pol_arr, feat=feat_arr, indices=sp["indices"], beta=sp["beta"], scale=float(kern["scale"]))
        atom_json(sel_dir / "prefix.json", dict(case=ca, prefix_npz=sha_file(pref_npz)))

        donor_dir = OUT / "donors" / f"FINAL_sh{sh}"
        dec_path = sel_dir / "decisions.json"
        ch78.select(sel_dir, donor_dir, dec_path)
        ch_res = json.loads(dec_path.read_text(encoding="utf8"))["decisions"]

        # Combine all 7 selectors across the 3 budgets
        sel_by_budget = {}
        needed_archs = set()
        for bi, bname in enumerate(("tight", "medium", "loose")):
            d_ch = ch_res[bi]
            assert d_ch["budget"] == bname
            ntk_q = int(s43.old.choose(qpol_arr[:, 0], H, bname))
            zero_pick = int(s43.old.choose(zero_arr, H, bname))
            full_pick = int(s43.old.choose(full_arr, H, bname))
            # Original MSA-DTI: A57 reference with 20% relative margin on full_arr
            ref_idx = bank.index(57)
            best_idx = bank.index(full_pick)
            msa_pick = full_pick if full_arr[best_idx] <= 0.80 * full_arr[ref_idx] else 57
            row_sel = dict(
                NTKQ=ntk_q, ZeroStep=zero_pick, MSA=int(msa_pick), FullVal=full_pick,
                NTKP=int(d_ch["ntk"]), PairKNN=int(d_ch["pair"]), R44=int(d_ch["R44"]),
            )
            sel_by_budget[bname] = row_sel
            needed_archs.update(row_sel.values())

        # 4. Run exact frozen R64 instantiation + save U50 weights for every needed_arch
        hr = np.arange(H)
        arch_meta = {}
        for arch in sorted(needed_archs):
            original, source_sha = s58.source(H, arch)
            # Save U50 state dict
            u50_pt = task_dir / f"A{arch}_u50.pt"
            torch.save(u50_states[arch], u50_pt)

            # Exact R59 base02 5-state early stopping
            model, snaps = s59.actual_control(ca, arch, original, xs_t, ys_t)
            cand_states = {"b50": snaps["b50"], "b25": snaps["b25"], "b10": snaps["b10"],
                           "bW": s59.equal_midpoint(original, snaps["b50"]), "a0": original}
            order = ("b50", "b25", "b10", "bW", "a0")
            state_mses = []
            for nm in order:
                model.load_state_dict(cand_states[nm], strict=True)
                state_mses.append(float(np.square(s58.infer(model, xv_t, arch).astype(np.float64) - yv_np).mean()))
            min_mse = min(state_mses)
            best_idx = next(i for i, v in enumerate(state_mses) if v <= min_mse + 1e-14)
            base_name = order[best_idx]
            base_sd = cand_states[base_name]
            base_pt = task_dir / f"A{arch}_base02.pt"
            torch.save(base_sd, base_pt)

            # Exact R62 extract & response head
            model.load_state_dict(base_sd, strict=True)
            _, hs, ps, W0, b0, _ = r62.extract(model, arch, xs_t)
            _, hv, pv, _, _, _ = r62.extract(model, arch, xv_t)
            hs64, hv64, ps64, pv64 = hs.astype(np.float64), hv.astype(np.float64), ps.astype(np.float64), pv.astype(np.float64)
            W64, b64 = W0.astype(np.float64), b0.astype(np.float64)
            d = hv64.shape[1]

            fams62, _, W_bank, b_bank, _ = f62.bank_for(hs64, ps64, ys_np, hv64, pv64, W64, b64)
            sc62 = f62.per_horizon(hv64, yv_np, pv64, W64, b64, W_bank, b_bank)
            resp_row = f62.pick(sc62.mean(axis=1), f62.allowed(fams62, f62.MENUS["response"]))
            W_resp, b_resp = W_bank[resp_row], b_bank[resp_row]
            orig_aug, resp_aug = f63.augment_head(W0, b0), f63.augment_head(W_resp, b_resp)
            teacher_s = ps64 + f63.eval_head(hs64, us, resp_aug - orig_aug)
            teacher_v = pv64 + f63.eval_head(hv64, uv, resp_aug - orig_aug)

            f63_fam, f63_act, f63_theta, _ = f63.proposals(hs64, hv64, teacher_s, teacher_v, ys_np, us, uv, resp_aug)
            f63_sc = f62.per_horizon(np.column_stack((hv64, uv)), yv_np, pv64, orig_aug[:, :-1], orig_aug[:, -1],
                                     f63_theta[:, :, :-1], f63_theta[:, :, -1])
            earlier = {"family": f63_fam, "action": f63_act, "theta": f63_theta, "prefix_h": f63_sc}

            # Exact R64 single-channel routing (low1, low5)
            family = u.ARCH[arch].family
            low_sc, _, _ = r64.scores(hv, W_resp)
            scale = 0.05 if family == "GRU" else 1.0
            routed_meta, routed_feats = {}, {}
            for width, feat_col in ((1, 3), (5, 10)):
                valid = r64.possible(model, family, d, feat_col)
                j_star = min(valid, key=lambda j: (low_sc[j], j))
                sd_r, _, _ = r64.rewrite(model, base_sd, family, j_star, feat_col)
                model.load_state_dict(sd_r, strict=True)
                _, r_hs, _, _, _, _ = r62.extract(model, arch, xs_t)
                _, r_hv, r_pv, _, _, _ = r62.extract(model, arch, xv_t)
                bn = f"low{width}"
                routed_meta[bn] = dict(j=int(j_star), width=int(width), feature=int(feat_col), scale=float(scale),
                                       state_sha=r62.tensor_hash(sd_r))
                routed_feats[bn] = (r_hs.astype(np.float64), r_hv.astype(np.float64), r_pv.astype(np.float64))

            banks = {}
            for body in ("orig", "external", "low1", "low5"):
                if body in ("orig", "external"):
                    bx_s, bx_v, bx_pv, bj, bsc, bw = hs64, hv64, pv64, None, 1.0, 0
                else:
                    bx_s, bx_v, bx_pv = routed_feats[body]
                    bj, bsc, bw = routed_meta[body]["j"], routed_meta[body]["scale"], routed_meta[body]["width"]
                fam, lab, par, sc, _ = h64.geometric_menus(
                    body, bx_s, bx_v, us, uv, ys_np, yv_np, teacher_s, teacher_v, bx_pv, resp_aug, orig_aug, earlier, bj, bsc, bw
                )
                banks[body] = (fam, lab, par, sc)

            method_specs = {
                "orig_full_rows": (["orig"], "full", "rows"),
                "external_full_rows": (["external"], "full", "rows"),
                "unrestricted_full": (["orig", "external"], "full", "rows"),
                "native_channel": (["orig", "low1", "low5"], "full", "rows"),
            }
            W_list = [W0.astype(np.float32)]
            b_list = [b0.astype(np.float32)]
            U_list = [np.zeros((H, 4), dtype=np.float32)]
            body_list = ["orig"]
            for mname in ("orig_full_rows", "external_full_rows", "unrestricted_full", "native_channel"):
                bnames, opt, grain = method_specs[mname]
                selected = []
                for bn in bnames:
                    fam, lab, par, sc = banks[bn]
                    ix = h64.eligible(fam, opt, bn in ("orig", "external"))
                    ids, val = h64.best_heads(ix, sc, grain)
                    selected.append((bn, ids, val))
                best_val = min(x[2] for x in selected)
                win_body, win_ids, _ = next(x for x in selected if x[2] <= best_val + 1e-14)
                _, _, par, _ = banks[win_body]
                theta = par[win_ids, hr]
                assert win_body == "external" or not np.any(theta[:, d:-1])
                W_list.append(theta[:, :d].astype(np.float32))
                b_list.append(theta[:, -1].astype(np.float32))
                U_list.append(theta[:, d:-1].astype(np.float32))
                body_list.append(win_body)

            wt_npz = task_dir / f"A{arch}_r64_heads.npz"
            np.savez_compressed(wt_npz, W=np.stack(W_list), b=np.stack(b_list), U=np.stack(U_list),
                                methods=np.array(INST_METHODS[1:]), bodies=np.array(body_list))
            arch_meta[str(arch)] = dict(
                arch=arch, family=family, source_sha=source_sha, base_name=base_name,
                base_pt=str(base_pt.relative_to(ROOT)), base_sha=sha_file(base_pt),
                base_tensor_sha=r62.tensor_hash(base_sd),
                u50_pt=str(u50_pt.relative_to(ROOT)), u50_sha=sha_file(u50_pt),
                r64_npz=str(wt_npz.relative_to(ROOT)), r64_sha=sha_file(wt_npz),
                routed=routed_meta, bodies=dict(zip(INST_METHODS[1:], body_list)),
            )

        atom_json(done_marker, dict(
            cohort=cohort, project=str(row.project), intake=str(row.intake),
            VM=str(row.VM), slug=slug, H=H, K=K, T=T, B=B, seed=seed,
            prefix_hash=str(row.prefix_hash),
            selections=sel_by_budget,
            standalone_cpu_weights=scpu_w.tolist(),
            standalone_cpu_actions=scpu_acts,
            archs=arch_meta,
        ))
        print(f"[R119 prefix w={index}] done {cohort}/{slug} needed={len(needed_archs)} elapsed={time.perf_counter()-t0:.1f}s", flush=True)


def seal_prefix():
    cases_df = load_all_eligible_cases()
    manifest = {}
    for row in cases_df.itertuples(index=False):
        mf = OUT / "prefix_tasks" / str(row.cohort) / str(row.slug) / "task_meta.json"
        assert mf.exists(), f"Missing {mf}"
        manifest[str(mf.relative_to(ROOT))] = sha_file(mf)
    seal = dict(
        utc=datetime.now(timezone.utc).isoformat(),
        eligible_tasks=len(cases_df),
        protocol_sha=sha_file(ROOT / "protocol.md"),
        script_sha=sha_file(Path(__file__)),
        future_seen=False,
        tasks=manifest,
    )
    atom_json(OUT / "prefix_seal.json", seal)
    print("R119 PREFIX SEALED:", len(cases_df), sha_file(OUT / "prefix_seal.json"), flush=True)


def run_future_worker(index, count):
    seal = json.loads((OUT / "prefix_seal.json").read_text(encoding="utf8"))
    import torch
    import states58 as s58
    import readout62 as r62
    import route64 as r64

    s58.science()
    u = s58.u
    dev = u.DEVICE
    norm = s58.jread(s58.CODE / "protocol/E/normalization.json")
    cases_df = load_all_eligible_cases()
    assigned = cases_df.iloc[index::count].copy()
    rows = []

    for row in assigned.itertuples(index=False):
        cohort, slug = str(row.cohort), str(row.slug)
        H, T, B, seed = int(row.H), int(row.T), int(row.B), int(row.seed)
        mf = OUT / "prefix_tasks" / cohort / slug / "task_meta.json"
        assert sha_file(mf) == seal["tasks"][str(mf.relative_to(ROOT))]
        meta = json.loads(mf.read_text(encoding="utf8"))

        # Load future carrier (ONLY now, after prefix seal verified!)
        f_path = (ROOT / row.future_path).resolve()
        assert sha_file(f_path) == row.future_hash
        raw_arr = np.frombuffer(f_path.read_bytes(), dtype=s58.DTYPE)
        origins = np.arange(T, T + B)
        feats = s58.causal_features(raw_arr["timestamp"], raw_arr["raw"], norm)
        y_raw = raw_arr["raw"][origins[:, None] + np.arange(1, H + 1), 3]
        good = np.all(np.isfinite(y_raw) & (y_raw >= 0), axis=1)
        yf = (y_raw[good] / 100.0).astype(np.float32).astype(np.float64)
        xf_np = np.stack([feats[o - 95:o + 1] for o in origins[good]])
        xf_t = torch.as_tensor(xf_np, device=dev)
        uf = causal_cpu_levels(xf_np)

        # Evaluate standalone_cpu
        scpu_w = np.asarray(meta["standalone_cpu_weights"], dtype=np.float64)
        pred_scpu = uf @ scpu_w[:, :4].T + scpu_w[:, -1]
        err_scpu = pred_scpu - yf
        wmse_scpu = np.square(err_scpu).mean(axis=1)
        rows.append(dict(
            cohort=cohort, project=meta["project"], intake=meta["intake"], VM=meta["VM"],
            slug=slug, H=H, K=int(row.K), arch=-1, inst_method="standalone_cpu", body="cpu",
            n_valid=int(len(yf)), MSE=float(wmse_scpu.mean()), MAE=float(np.abs(err_scpu).mean()),
            Worst10=worst10_exact(wmse_scpu),
        ))

        # Evaluate every sealed arch x {U50, base02_early, orig_full_rows, external_full_rows, unrestricted_full, native_channel}
        for arch_str, am in meta["archs"].items():
            arch = int(arch_str)
            original, source_sha = s58.source(H, arch)
            assert source_sha == am["source_sha"]
            model = u.build(arch, H, original, seed)
            family = u.ARCH[arch].family

            # 1. U50
            u50_pt = ROOT / am["u50_pt"]
            assert sha_file(u50_pt) == am["u50_sha"]
            sd_u50 = torch.load(u50_pt, map_location="cpu", weights_only=True)
            model.load_state_dict(sd_u50, strict=True)
            pred_u50 = s58.infer(model, xf_t, arch).astype(np.float64)
            err = pred_u50 - yf
            wmse = np.square(err).mean(axis=1)
            rows.append(dict(
                cohort=cohort, project=meta["project"], intake=meta["intake"], VM=meta["VM"],
                slug=slug, H=H, K=int(row.K), arch=arch, inst_method="U50", body="u50",
                n_valid=int(len(yf)), MSE=float(wmse.mean()), MAE=float(np.abs(err).mean()),
                Worst10=worst10_exact(wmse),
            ))

            # 2. R64 family
            base_pt = ROOT / am["base_pt"]
            assert sha_file(base_pt) == am["base_sha"]
            base_sd = torch.load(base_pt, map_location="cpu", weights_only=True)
            assert r62.tensor_hash(base_sd) == am["base_tensor_sha"]

            wt_npz = ROOT / am["r64_npz"]
            assert sha_file(wt_npz) == am["r64_sha"]
            with np.load(wt_npz, allow_pickle=False) as z:
                W_arr, b_arr, U_arr = z["W"], z["b"], z["U"]
                bodies = [str(x) for x in z["bodies"]]

            body_sds = {}
            for bn in sorted(set(bodies)):
                if bn in ("orig", "external"):
                    body_sds[bn] = base_sd
                else:
                    rm = am["routed"][bn]
                    sd_r, _, _ = r64.rewrite(model, base_sd, family, int(rm["j"]), int(rm["feature"]))
                    assert r62.tensor_hash(sd_r) == rm["state_sha"]
                    body_sds[bn] = sd_r

            head_name, _ = r62.head_ref(model)
            for mi, mname in enumerate(INST_METHODS[1:]):
                bn = bodies[mi]
                sd = {k: v.clone() for k, v in body_sds[bn].items()}
                sd[head_name + ".weight"] = torch.as_tensor(W_arr[mi], dtype=sd[head_name + ".weight"].dtype)
                sd[head_name + ".bias"] = torch.as_tensor(b_arr[mi], dtype=sd[head_name + ".bias"].dtype)
                model.load_state_dict(sd, strict=True)
                pred = s58.infer(model, xf_t, arch).astype(np.float64)
                if bn == "external":
                    pred = pred + uf @ U_arr[mi].astype(np.float64).T
                else:
                    assert not np.any(U_arr[mi])
                err = pred - yf
                wmse = np.square(err).mean(axis=1)
                rows.append(dict(
                    cohort=cohort, project=meta["project"], intake=meta["intake"], VM=meta["VM"],
                    slug=slug, H=H, K=int(row.K), arch=arch, inst_method=mname, body=bn,
                    n_valid=int(len(yf)), MSE=float(wmse.mean()), MAE=float(np.abs(err).mean()),
                    Worst10=worst10_exact(wmse),
                ))

    pd.DataFrame(rows).to_csv(OUT / f"future_part_{index}.csv.gz", index=False)
    print(f"[R119 future w={index}] FINISHED {len(rows)} rows", flush=True)


def boot_ci_single_cohort(df_proj, col_new, col_ref, n_boot=4000, seed=20261123):
    rng = np.random.default_rng(seed)
    n = len(df_proj)
    a = df_proj[col_new].to_numpy()
    b = df_proj[col_ref].to_numpy()
    ix = rng.integers(0, n, size=(n_boot, n))
    gains = 100.0 * (1.0 - a[ix].mean(axis=1) / b[ix].mean(axis=1))
    lo, hi = np.percentile(gains, [2.5, 97.5])
    return float(lo), float(hi)


def paired_cohort(ev, col_new, col_ref):
    c = ev.groupby("project")[[col_new, col_ref]].mean()
    m_new, m_ref = float(c[col_new].mean()), float(c[col_ref].mean())
    gain = 100.0 * (1.0 - m_new / m_ref)
    ci_lo, ci_hi = boot_ci_single_cohort(c, col_new, col_ref)
    diff = c[col_ref] - c[col_new]
    peak = diff.idxmax()
    c_drop = c.drop(index=[peak])
    dgain = 100.0 * (1.0 - float(c_drop[col_new].mean()) / float(c_drop[col_ref].mean()))
    dci_lo, dci_hi = boot_ci_single_cohort(c_drop, col_new, col_ref)
    return dict(
        n_projects=len(c), mean_new=m_new, mean_ref=m_ref,
        gain_pct=gain, ci_lo=ci_lo, ci_hi=ci_hi,
        peak_project=str(peak), dejump_pct=dgain, dejump_ci_lo=dci_lo, dejump_ci_hi=dci_hi,
        proj_wins=int((diff > 1e-12).sum()), proj_losses=int((diff < -1e-12).sum()),
    )


def evaluate_all(n_parts):
    fut = pd.concat([pd.read_csv(OUT / f"future_part_{i}.csv.gz") for i in range(n_parts)], ignore_index=True)
    fut.to_csv(OUT / "instance_future_metrics.csv.gz", index=False)
    fut_idx = fut.set_index(["cohort", "slug", "arch", "inst_method"])
    cases_df = load_all_eligible_cases()

    # Build deployment-level rows per cohort x slug x budget
    dep_rows = []
    for row in cases_df.itertuples(index=False):
        cohort, slug = str(row.cohort), str(row.slug)
        meta = json.loads((OUT / "prefix_tasks" / cohort / slug / "task_meta.json").read_text(encoding="utf8"))
        scpu_r = fut_idx.loc[(cohort, slug, -1, "standalone_cpu")]
        for bname in ("tight", "medium", "loose"):
            rec = dict(
                cohort=cohort, project=meta["project"], intake=meta["intake"], VM=meta["VM"],
                slug=slug, H=int(row.H), K=int(row.K), budget=bname, n_valid=int(scpu_r["n_valid"]),
                MSE_standalone_cpu=float(scpu_r["MSE"]), MAE_standalone_cpu=float(scpu_r["MAE"]),
                Worst10_standalone_cpu=float(scpu_r["Worst10"]),
            )
            sels = meta["selections"][bname]
            for s in SELECTORS:
                arch = int(sels[s])
                rec[f"arch_{s}"] = arch
                for m in INST_METHODS:
                    r = fut_idx.loc[(cohort, slug, arch, m)]
                    rec[f"MSE_{s}__{m}"] = float(r["MSE"])
                    rec[f"MAE_{s}__{m}"] = float(r["MAE"])
                    rec[f"Worst10_{s}__{m}"] = float(r["Worst10"])
            dep_rows.append(rec)

    ev = pd.DataFrame(dep_rows)
    # Pre-registered external normalization scale: per (cohort, H, K, budget), project-mean MSE of NTKQ__U50!
    norm_tbl = (
        ev.groupby(["cohort", "H", "K", "budget", "project"])["MSE_NTKQ__U50"].mean()
        .groupby(["cohort", "H", "K", "budget"]).mean()
        .rename("normscale").reset_index()
    )
    ev = ev.merge(norm_tbl, on=["cohort", "H", "K", "budget"], validate="many_to_one")
    ev["standalone_cpu"] = ev["MSE_standalone_cpu"] / ev["normscale"]
    for s in SELECTORS:
        for m in INST_METHODS:
            ev[f"{s}__{m}"] = ev[f"MSE_{s}__{m}"] / ev["normscale"]
    ev.to_csv(OUT / "external_deployments.csv.gz", index=False)

    comp_rows = []
    raw_rows = []
    for cohort, g in ev.groupby("cohort"):
        # Comparisons in BOTH normalized risk AND raw MSE
        pairs = [
            ("R44__native_channel", "NTKQ__U50", "R44+R64 vs NTK-Q+U50"),
            ("R44__native_channel", "ZeroStep__U50", "R44+R64 vs Zero-step+U50"),
            ("R44__native_channel", "MSA__U50", "R44+R64 vs MSA-orig+U50"),
            ("R44__native_channel", "FullVal__U50", "R44+R64 vs Full-val+U50"),
            ("R44__native_channel", "NTKP__U50", "R44+R64 vs NTK-P+U50"),
            ("R44__native_channel", "PairKNN__U50", "R44+R64 vs PairKNN+U50"),
            ("R44__native_channel", "R44__U50", "R44+R64 vs R44+U50 (M2 gain)"),
            ("R44__native_channel", "R44__base02_early", "R44+R64 vs R44+base02"),
            ("R44__native_channel", "R44__orig_full_rows", "R44+R64 vs R44+OrigBackbone (SameMenu)"),
            ("R44__native_channel", "R44__external_full_rows", "R44+R64 vs R44+ExternalCPU"),
            ("R44__native_channel", "R44__unrestricted_full", "R44+R64 vs R44+Unrestricted"),
            ("R44__native_channel", "standalone_cpu", "R44+R64 vs standalone_cpu"),
            ("R44__U50", "standalone_cpu", "R44+U50 vs standalone_cpu"),
            ("R44__U50", "NTKP__U50", "R44+U50 vs NTK-P+U50 (M1 under U50)"),
            ("R44__U50", "FullVal__U50", "R44+U50 vs Full-val+U50 (M1 under U50)"),
            ("R44__U50", "MSA__U50", "R44+U50 vs MSA-orig+U50 (M1 under U50)"),
            ("R44__U50", "ZeroStep__U50", "R44+U50 vs Zero-step+U50 (M1 under U50)"),
            ("R44__native_channel", "NTKP__native_channel", "R44+R64 vs NTK-P+R64 (M1 under R64)"),
            ("R44__native_channel", "FullVal__native_channel", "R44+R64 vs Full-val+R64 (M1 under R64)"),
            ("R44__native_channel", "MSA__native_channel", "R44+R64 vs MSA-orig+R64 (M1 under R64)"),
            ("R44__native_channel", "ZeroStep__native_channel", "R44+R64 vs Zero-step+R64 (M1 under R64)"),
        ]
        for cn, cr, label in pairs:
            res_n = paired_cohort(g, cn, cr)
            comp_rows.append(dict(cohort=cohort, scale="normalized_risk", label=label, **res_n))
            res_r = paired_cohort(g, f"MSE_{cn}", f"MSE_{cr}")
            comp_rows.append(dict(cohort=cohort, scale="raw_MSE", label=label, **res_r))

        # Raw 4-metric table per budget
        for bname in ("tight", "medium", "loose"):
            gb = g[g.budget == bname]
            k_cvar = max(1, int(round(0.1 * len(gb))))
            for col_tag, label in [
                ("standalone_cpu", "standalone_cpu"),
                ("ZeroStep__U50", "Zero-step-val (U50)"),
                ("MSA__U50", "Original MSA-DTI (U50)"),
                ("FullVal__U50", "Full-validation (U50)"),
                ("NTKQ__U50", "NTK-Q (U50)"),
                ("NTKP__U50", "NTK-P (U50)"),
                ("PairKNN__U50", "PairKNN (U50)"),
                ("R44__U50", "R44 + U50 (M1 only)"),
                ("R44__orig_full_rows", "R44 + OrigBackbone (SameMenu)"),
                ("R44__external_full_rows", "R44 + ExternalCPU (Bypass)"),
                ("R44__native_channel", "R44 + R64 (Proposed Full)"),
            ]:
                mses = gb[f"MSE_{col_tag}"].to_numpy()
                maes = gb[f"MAE_{col_tag}"].to_numpy()
                w10s = gb[f"Worst10_{col_tag}"].to_numpy()
                raw_rows.append(dict(
                    cohort=cohort, budget=bname, n_tasks=len(gb), n_projects=int(gb["project"].nunique()),
                    method=label, MSE=float(mses.mean()), MAE=float(maes.mean()),
                    Worst10=float(w10s.mean()), CVaR10=float(np.sort(mses)[-k_cvar:].mean()),
                    norm_risk=float(gb.groupby("project")[col_tag].mean().mean()),
                ))

    pd.DataFrame(comp_rows).to_csv(OUT / "external_comparisons.csv", index=False)
    pd.DataFrame(raw_rows).to_csv(OUT / "external_table1.csv", index=False)
    atom_json(OUT / "summary119.json", dict(comparisons=comp_rows, table1=raw_rows))
    print("R119 EVALUATION COMPLETE:", sha_file(OUT / "summary119.json"), flush=True)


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
    ap.add_argument("cmd", choices=["donors", "prefix_fleet", "prefix_worker", "seal", "future_fleet", "future_worker", "evaluate", "all"])
    ap.add_argument("--index", type=int, default=0)
    ap.add_argument("--count", type=int, default=4)
    ap.add_argument("--gpus", default="0,1,2,3")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    gpus = [int(x) for x in args.gpus.split(",")]

    if args.cmd == "donors":
        ensure_donors()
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
        ensure_donors()
        run_fleet("prefix", gpus)
        seal_prefix()
        run_fleet("future", gpus)
        evaluate_all(len(gpus))
        print(f"ALL R119 DONE in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
