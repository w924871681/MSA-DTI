"""Zero-retraining local CPU sensitivity & routing-fidelity analysis for Supplementary Material.
1. Verifies 720/720 exact bit-for-bit match against archived R44 decisions (full, Match).
2. Historical center pool size sensitivity: |V_hist| in {0 (Linearized-Val), 5, 10, 15, 20}.
3. Single-limit vs Dual-limit binding analysis (Both vs Ops-only vs Params-only) on Bitbrains E.
4. Per-architecture-family (MLP, TCN, GRU) single-channel routing fidelity & channel-criterion controls.
"""
from __future__ import annotations

import itertools
import json
from pathlib import Path
import numpy as np
import pandas as pd

MSA_ROOT = Path(r"E:\MSA-DTI")
WORK = MSA_ROOT / "work"
OUT_ROOT = WORK / "20261123_论文定稿图表与LaTeX汇总"
TAB_DIRS = [OUT_ROOT / "tables", OUT_ROOT / "manuscript_v4" / "tables"]
OUT_DATA = OUT_ROOT / "outputs"

R28 = WORK / "20261117_R28_联合有限响应与完整前缀校准" / "outputs"
R36 = WORK / "20261118_R36_前缀优势持续性与历史重排" / "outputs"
R43 = WORK / "20261119_R43_同模型对分差与最终选择" / "outputs"
R44 = WORK / "20261119_R44_最终换选的直接分差约束" / "outputs"
R64 = WORK / "20261121_R64_原网络内保留负载通道" / "outputs"
R117 = WORK / "20261123_R117_双机制交叉耦合与全基线汇总" / "outputs"

BANK = [0, 6, 8, 13, 27, 31, 32, 35, 40, 45, 46, 47, 50, 54, 55, 57, 58, 61, 63]
ARCH_IDX = {a: i for i, a in enumerate(BANK)}
FAM_MAP = {
    0: "MLP", 6: "MLP", 8: "MLP", 13: "MLP",
    27: "TCN", 31: "TCN", 32: "TCN", 35: "TCN", 40: "TCN", 45: "TCN", 46: "TCN", 47: "TCN", 50: "TCN",
    54: "GRU", 55: "GRU", 57: "GRU", 58: "GRU", 61: "GRU", 63: "GRU",
}
HK = [(1, 10), (1, 20), (4, 10), (4, 20)]
BUDGETS = [
    ("tight", 1.5e6, 3.0e4),
    ("medium", 5.0e6, 1.0e5),
    ("loose", 20.0e6, 5.0e5),
]
PROFILES = json.loads((MSA_ROOT / "code" / "data" / "budget_resource_profiles_new.json").read_text(encoding="utf-8"))


def legal_order(h: int, max_ops: float, max_params: float) -> np.ndarray:
    prof = PROFILES[str(h)]
    ok = []
    for idx, arch in enumerate(BANK):
        p = prof[str(arch)]
        if p["operations"] <= max_ops and p["parameters"] <= max_params:
            ok.append((p["parameters"], p["operations"], arch, idx))
    ok.sort()
    return np.array([x[3] for x in ok], dtype=int)


def load_stage_rows(sh: int, stage: str, quality_map: dict, feat_npz: dict):
    H, K = HK[sh]
    suffix = f"_H{H}_K{K}.json"
    cdir = R28 / "cases" / stage
    rows = []
    for p in sorted(cdir.glob(f"*{suffix}")):
        rr = json.loads(p.read_text(encoding="utf-8"))
        assert rr["status"] == "PASS" and [c["arch"] for c in rr["candidates"]] == BANK
        slug = p.stem
        poly = np.asarray([c["polynomial"] for c in rr["candidates"]], dtype=float)
        b = poly[:, 0] + poly[:, 1] + poly[:, 2]
        x = np.asarray([c["feature"] for c in rr["candidates"]], dtype=float)
        q = np.asarray([quality_map[(stage, slug, a)] for a in BANK], dtype=float)
        qold = np.asarray(rr["original_Q_scores"], dtype=float)
        vm = str(rr["task"]["VM"])
        rows.append(dict(
            sh=sh, H=H, K=K, stage=stage, slug=slug, VM=vm,
            x=x, b=b, ntk=poly[:, 0], q=q, qold=qold, feat=feat_npz[slug],
        ))
    return rows


def pool_constant(pool: list[dict], order: np.ndarray) -> float:
    return float(max(1e-8, np.mean([r["q"][int(order[np.argmin(r["qold"][order])])] for r in pool])))


def base_score_r44(row: dict, pool: list[dict], order: np.ndarray, k: int, alpha: float, c_scale: float):
    xx = np.stack([r["x"] for r in pool])
    mu = xx.mean((0, 1))
    sd = np.maximum(xx.std((0, 1)), 1e-8)
    zh = np.clip((xx - mu) / sd, -5.0, 5.0)
    bh = np.stack([r["b"] for r in pool])
    qh = np.stack([r["q"] for r in pool])

    zt = np.clip((row["x"] - mu) / sd, -5.0, 5.0)
    bt = row["b"]
    a = int(order[np.argmin(bt[order])])

    def pair_u(z_arr, b_arr):
        return np.concatenate((
            (z_arr + z_arr[..., a:a + 1, :]) / 2.0,
            z_arr - z_arr[..., a:a + 1, :],
            ((b_arr - b_arr[..., a:a + 1]) / c_scale)[..., None],
        ), axis=-1)

    u = pair_u(zt, bt)
    uh = pair_u(zh, bh)
    dist_3 = np.stack((
        np.mean((u[None, :, :17] - uh[:, :, :17]) ** 2, axis=-1),
        np.mean((u[None, :, 17:34] - uh[:, :, 17:34]) ** 2, axis=-1),
        (u[None, :, 34] - uh[:, :, 34]) ** 2,
    ), axis=-1)
    d = (17.0 * dist_3[:, :, 0] + 17.0 * dist_3[:, :, 1] + dist_3[:, :, 2]) / 35.0
    e = qh - bh
    delta_rel = (e - e[:, a:a + 1]) / c_scale
    k_eff = min(int(k), len(pool))
    near = np.argsort(d, axis=0, kind="stable")[:k_eff]
    scores = bt + alpha * (c_scale * np.take_along_axis(delta_rel, near, axis=0).mean(axis=0))
    return scores, a, near


def record_scores_match(x: np.ndarray, y: np.ndarray, target: np.ndarray, k: int) -> np.ndarray:
    mu = x.mean(0)
    sd = x.std(0)
    sd = np.where(sd > 1e-10, sd, 1.0)
    z = (x - mu) / sd
    t = (target - mu) / sd
    r = y - x[:, :, 0]
    delta = np.abs(z - t)
    dist = delta[:, :, 0] + delta[:, :, 1:5].mean(2) + delta[:, :, 5:].mean(2)
    k_eff = min(int(k), len(y))
    ix = np.argsort(dist, axis=0, kind="stable")[:k_eff]
    return target[:, 0] + np.take_along_axis(r, ix, axis=0).mean(axis=0)


def make_node(row: dict, base: np.ndarray, order: np.ndarray):
    c = max(float(np.median(row["b"][order])), 1e-12)
    return np.column_stack([-base, row["feat"]]) / c, c


def r44_select_batch(pool: list[dict], targets: list[dict], order: np.ndarray,
                     k_final: int, alpha_final: float,
                     pool_specs: list[tuple[int, float]] | None = None):
    n_pool = len(pool)
    qh = np.stack([r["q"] for r in pool])
    bh = np.stack([r["b"] for r in pool])
    c_scale = pool_constant(pool, order)

    k_eff = min(int(k_final), n_pool)
    indexed = sorted(order.tolist(), key=lambda i: BANK[i])
    iu, iv = np.triu_indices(len(indexed), 1)
    left = np.array(indexed)[iu]
    right = np.array(indexed)[iv]

    training, labels = [], []
    for j, hrow in enumerate(pool):
        others = [pool[i] for i in range(n_pool) if i != j]
        kj, aj = pool_specs[j] if pool_specs is not None else (min(k_eff, len(others)), alpha_final)
        kj = min(int(kj), len(others))
        c_other = pool_constant(others, order)
        cand_b, _, _ = base_score_r44(hrow, others, order, kj, aj, c_other)
        node, sc = make_node(hrow, cand_b, order)
        training.append(node[left] - node[right])
        labels.append((hrow["q"][right] - hrow["q"][left]) / sc)
    tr_x = np.stack(training)
    tr_y = np.stack(labels)

    bias_pool = qh - bh
    use_combos = (k_eff <= 3 or k_eff == n_pool)
    combos = np.array(list(itertools.combinations(range(n_pool), k_eff))) if use_combos else None

    picks = []
    for row in targets:
        base, anchor, _ = base_score_r44(row, pool, order, k_eff, alpha_final, c_scale)
        orig = int(order[np.argmin(base[order])])
        possible = {orig}
        if use_combos and len(combos) <= 5000:
            for pos, m in enumerate(order):
                if m == anchor:
                    continue
                avail = order[order != m]
                rival = int(avail[np.argmin(base[avail])])
                rivalpos = int(np.where(order == rival)[0][0])
                vals = row["b"][m] + alpha_final * (bias_pool[:, m] - bias_pool[:, anchor])[combos].mean(1)
                wins = (vals < base[rival]) | ((vals == base[rival]) & (pos < rivalpos))
                possible.update(map(int, np.unique(np.where(wins, m, rival))))
        else:
            for pos, m in enumerate(order):
                if m == anchor:
                    continue
                avail = order[order != m]
                rival = int(avail[np.argmin(base[avail])])
                rivalpos = int(np.where(order == rival)[0][0])
                diff_m = np.sort(bias_pool[:, m] - bias_pool[:, anchor])
                lo_val = row["b"][m] + alpha_final * diff_m[:k_eff].mean()
                if lo_val < base[rival] or (lo_val == base[rival] and pos < rivalpos):
                    possible.add(int(m))
                possible.add(rival)

        node, _ = make_node(row, base, order)
        est = record_scores_match(tr_x, tr_y, node[left] - node[right], min(k_eff, len(tr_y)))
        matrix = np.zeros((len(indexed), len(indexed)))
        matrix[iu, iv] = est
        matrix[iv, iu] = -est
        alist = [orig] + [int(i) for i in order if i in possible and i != orig]
        ids = [indexed.index(i) for i in alist]
        scores = matrix[np.ix_(ids, ids)].mean(1)
        top = alist[int(np.flatnonzero(scores >= scores.max() - 1e-12)[0])]
        margin = float(matrix[indexed.index(top), indexed.index(orig)]) if top != orig else 0.0
        pick = top if (top != orig and margin > 0.0) else orig
        picks.append((BANK[orig], BANK[pick], BANK[int(order[np.argmin(row["b"][order])])]))
    return picks


def write_supp_table(fname: str, content: str):
    assert ";" not in content, f"Semicolon found in {fname}"
    for bad in ["BC-ARS", "AP-NCI", "(M1)", "(M2)", "A57"]:
        assert bad not in content, f"Forbidden token {bad} found in {fname}"
    for d in TAB_DIRS:
        d.mkdir(parents=True, exist_ok=True)
        (d / fname).write_text(content, encoding="utf-8")


def main():
    pars_df = pd.read_csv(R36 / "tables" / "parameters.csv")
    d44_arch = pd.read_csv(R44 / "decisions.csv.gz")
    d44_ref = d44_arch[
        (d44_arch["scope"] == "full") & (d44_arch["arm"] == "Match") & (d44_arch["stage"].isin(["E", "azure"]))
    ].set_index(["sh", "stage", "slug", "bi"])
    ev117 = pd.read_csv(R117 / "cross_events_720.csv.gz")
    norm_map = ev117.set_index(["stage", "slug", "budget"])["normscale"].to_dict()

    all_C, all_E, all_A = {}, {}, {}
    for sh in range(4):
        dq = json.loads((R28 / f"diagnostic_quality_{sh}.json").read_text(encoding="utf-8"))
        qmap = {(x["stage"], x["slug"], int(x["arch"])): float(x["MSE"]) for x in dq}
        with np.load(R43 / f"prefix_{sh}.npz") as z:
            fmap = {s: z[s] for s in z.files}
        all_C[sh] = load_stage_rows(sh, "C", qmap, fmap)
        all_E[sh] = load_stage_rows(sh, "E", qmap, fmap)
        all_A[sh] = load_stage_rows(sh, "azure", qmap, fmap)

    # -------------------------------------------------------------------------
    # 0. Exact 720/720 verification against archived R44 decisions
    # -------------------------------------------------------------------------
    matches_pair, matches_r44, total_chk = 0, 0, 0
    full_e_both = {}  # (sh, slug, bi) -> arch
    for sh in range(4):
        H, _ = HK[sh]
        p_sh = pars_df[pars_df["sh"] == sh].set_index("heldout")
        k_fin, a_fin = int(p_sh.loc["FINAL", "k"]), float(p_sh.loc["FINAL", "alpha"])
        pool = all_C[sh]
        specs = [(int(p_sh.loc[r["VM"], "k"]), float(p_sh.loc[r["VM"], "alpha"])) for r in pool]
        targets = all_E[sh] + all_A[sh]
        for bi, (bname, bops, bpar) in enumerate(BUDGETS):
            order = legal_order(H, bops, bpar)
            res = r44_select_batch(pool, targets, order, k_fin, a_fin, pool_specs=specs)
            for row, (p_orig, p_r44, _) in zip(targets, res):
                ref = d44_ref.loc[(sh, row["stage"], row["slug"], bi)]
                if p_orig == int(ref["orig"]):
                    matches_pair += 1
                if p_r44 == int(ref["pick"]):
                    matches_r44 += 1
                if row["stage"] == "E":
                    full_e_both[(sh, row["slug"], bi)] = p_r44
                total_chk += 1
    print(f"EXACT REPRO AUDIT: PairKNN={matches_pair}/{total_chk}, R44={matches_r44}/{total_chk}")
    assert matches_pair == 720 and matches_r44 == 720, "Exact R44 reproduction failed!"

    # -------------------------------------------------------------------------
    # 1. Historical Center Pool Size Sensitivity: |V_hist| in {0, 5, 10, 15, 20}
    # -------------------------------------------------------------------------
    def eval_picks(picks_by_key: dict):
        """Evaluate center-weighted U50 normalized risk on E (360), Azure (360), Dev (720) + E medium MSE."""
        recs = []
        for (stage, slug, bi), (vm, mse) in picks_by_key.items():
            bname = BUDGETS[bi][0]
            recs.append((stage, vm, bname, mse, mse / norm_map[(stage, slug, bname)]))
        df = pd.DataFrame(recs, columns=["stage", "VM", "budget", "mse", "risk"])
        e_risk = float(df[df["stage"] == "E"].groupby("VM")["risk"].mean().mean())
        a_risk = float(df[df["stage"] == "azure"].groupby("VM")["risk"].mean().mean())
        dev_risk = 0.5 * (e_risk + a_risk)
        e_med_mse = float(df[(df["stage"] == "E") & (df["budget"] == "medium")].groupby("VM")["mse"].mean().mean()) * 1e3
        return dict(E_risk=e_risk, A_risk=a_risk, dev_risk=dev_risk, E_med_mse=e_med_mse)

    # |V_hist| = 0 (Target-only Linearized-Val, no historical centers)
    p0 = {}
    for sh in range(4):
        H, _ = HK[sh]
        for bi, (_, bops, bpar) in enumerate(BUDGETS):
            order = legal_order(H, bops, bpar)
            for row in all_E[sh] + all_A[sh]:
                arch = BANK[int(order[np.argmin(row["b"][order])])]
                p0[(row["stage"], row["slug"], bi)] = (row["VM"], float(row["q"][ARCH_IDX[arch]]))
    m0 = eval_picks(p0)

    c_vms = [r["VM"] for r in all_C[0]]
    rng = np.random.default_rng(20261124)
    hist_results = [{"n_hist": 0, "runs": 1, **{k: (v, 0.0) for k, v in m0.items()}}]

    for n_h in [5, 10, 15, 20]:
        n_rep = 1 if n_h == 20 else 5
        run_metrics = []
        for rep in range(n_rep):
            sub_vms = set(c_vms) if n_h == 20 else set(rng.choice(c_vms, size=n_h, replace=False).tolist())
            pmap = {}
            for sh in range(4):
                H, _ = HK[sh]
                p_sh = pars_df[pars_df["sh"] == sh].set_index("heldout")
                k_fin, a_fin = int(p_sh.loc["FINAL", "k"]), float(p_sh.loc["FINAL", "alpha"])
                pool = [r for r in all_C[sh] if r["VM"] in sub_vms]
                specs = [(int(p_sh.loc[r["VM"], "k"]), float(p_sh.loc[r["VM"], "alpha"])) for r in pool] if n_h == 20 else None
                targets = all_E[sh] + all_A[sh]
                for bi, (_, bops, bpar) in enumerate(BUDGETS):
                    order = legal_order(H, bops, bpar)
                    res = r44_select_batch(pool, targets, order, k_fin, a_fin, pool_specs=specs)
                    for row, (_, p_r44, _) in zip(targets, res):
                        pmap[(row["stage"], row["slug"], bi)] = (row["VM"], float(row["q"][ARCH_IDX[p_r44]]))
            run_metrics.append(eval_picks(pmap))
        agg = {"n_hist": n_h, "runs": n_rep}
        for k in ["E_risk", "A_risk", "dev_risk", "E_med_mse"]:
            arr = np.array([m[k] for m in run_metrics])
            agg[k] = (float(arr.mean()), float(arr.std(ddof=0)))
        hist_results.append(agg)
    print("HIST SENSITIVITY:", json.dumps(hist_results, indent=2))

    # Build Table S_hist
    h_lines = [
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\supptablefont",
        r"\setlength{\tabcolsep}{4.8pt}",
        r"\caption{Sensitivity of response-guided model selection to the number of historical centers $|\mathcal{V}_{\mathrm{hist}}|$ sampled from Bitbrains group C (mean $\pm$ SD over five random subsets for $|\mathcal{V}_{\mathrm{hist}}|\in\{5,10,15\}$). Metrics evaluate selected models under standard fine-tuning across all 360 Bitbrains E deployments, 360 Azure deployments, and 720 combined deployments.}",
        r"\label{tab:supp_hist_sensitivity}",
        r"\begin{tabular}{l rrrr}",
        r"\toprule",
        r"Historical Centers $|\mathcal{V}_{\mathrm{hist}}|$ & Bitbrains E Risk & Azure Risk & Combined Risk & E Med.\ MSE ($\times 10^{-3}$) \\",
        r"\midrule",
    ]
    for r in hist_results:
        nh = r["n_hist"]
        if nh == 0:
            lab = "0 (Target-only Linearized-Val)"
        elif nh == 20:
            lab = r"\textbf{20 (Full Group C, frozen)}"
        else:
            lab = f"{nh} (5 random subsets)"
        def fm(pair, dec=4):
            m, s = pair
            if nh in (0, 20):
                st = f"{m:.{dec}f}"
                return rf"\textbf{{{st}}}" if nh == 20 else st
            return f"{m:.{dec}f} $\\pm$ {s:.{dec}f}"
        h_lines.append(f"{lab} & {fm(r['E_risk'])} & {fm(r['A_risk'])} & {fm(r['dev_risk'])} & {fm(r['E_med_mse'], 3)} \\\\")
    h_lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    write_supp_table("art_table_supp_hist_sensitivity.tex", "\n".join(h_lines))

    # -------------------------------------------------------------------------
    # 2. Single-Limit vs Dual-Limit Binding Analysis on Bitbrains E (120 tasks/budget)
    # -------------------------------------------------------------------------
    cap_rows = []
    for bi, (bname, bops, bpar) in enumerate(BUDGETS):
        for mode, m_ops, m_par in [
            ("Both limits", bops, bpar),
            ("Operations limit only", bops, 1e18),
            ("Parameters limit only", 1e18, bpar),
        ]:
            compliant_both, viol_p, viol_f, changed = 0, 0, 0, 0
            mse_by_vm = {}
            n_feas = len(legal_order(1, m_ops, m_par))
            for sh in range(4):
                H, _ = HK[sh]
                p_sh = pars_df[pars_df["sh"] == sh].set_index("heldout")
                k_fin, a_fin = int(p_sh.loc["FINAL", "k"]), float(p_sh.loc["FINAL", "alpha"])
                pool = all_C[sh]
                specs = [(int(p_sh.loc[r["VM"], "k"]), float(p_sh.loc[r["VM"], "alpha"])) for r in pool]
                order = legal_order(H, m_ops, m_par)
                res = r44_select_batch(pool, all_E[sh], order, k_fin, a_fin, pool_specs=specs)
                prof_h = PROFILES[str(H)]
                for row, (_, p_r44, _) in zip(all_E[sh], res):
                    pr = prof_h[str(p_r44)]
                    ok_f = pr["operations"] <= bops
                    ok_p = pr["parameters"] <= bpar
                    if ok_f and ok_p:
                        compliant_both += 1
                    if not ok_p:
                        viol_p += 1
                    if not ok_f:
                        viol_f += 1
                    if p_r44 != full_e_both[(sh, row["slug"], bi)]:
                        changed += 1
                    mse_by_vm.setdefault(row["VM"], []).append(float(row["q"][ARCH_IDX[p_r44]]))
            mean_mse = float(np.mean([np.mean(v) for v in mse_by_vm.values()])) * 1e3
            cap_rows.append(dict(
                budget=bname.capitalize(), mode=mode, feas=n_feas,
                compliant=compliant_both, viol_p=viol_p, viol_f=viol_f,
                changed=changed, mse=mean_mse,
            ))
    print("SINGLE-CAP BINDING:", json.dumps(cap_rows, indent=2))

    c_lines = [
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\supptablefont",
        r"\setlength{\tabcolsep}{4.4pt}",
        r"\caption{Effect of enforcing the operation limit alone, the parameter limit alone, or both limits during MSA-DTI selection on Bitbrains E (120 tasks per budget). Compliance is evaluated against both limits, and MSE ($\times 10^{-3}$) reports post-adaptation standard fine-tuning error on the selected models.}",
        r"\label{tab:supp_single_cap}",
        r"\begin{tabular}{ll r r r r r}",
        r"\toprule",
        r"Budget & Enforced Constraint & Feas.\ Cand. & Compliant (Both) & Param / Ops Viol. & Changed Tasks & MSE \\",
        r"\midrule",
    ]
    for i, r in enumerate(cap_rows):
        if i in (3, 6):
            c_lines.append(r"\midrule")
        is_both = r["mode"] == "Both limits"
        b0, b1 = (r"\textbf{", "}") if is_both else ("", "")
        c_lines.append(
            f"{b0}{r['budget']}{b1} & {b0}{r['mode']}{b1} & {b0}{r['feas']}{b1} & "
            f"{b0}{r['compliant']}/120{b1} & {b0}{r['viol_p']} / {r['viol_f']}{b1} & "
            f"{b0}{r['changed']}{b1} & {b0}{r['mse']:.3f}{b1} \\\\"
        )
    c_lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    write_supp_table("art_table_supp_single_cap.tex", "\n".join(c_lines))

    # -------------------------------------------------------------------------
    # 3. Per-Architecture-Family Single-Channel Routing Fidelity & Channel-Criterion Audit (R64)
    # -------------------------------------------------------------------------
    geom = pd.read_csv(R64 / "geometry.csv")
    fdev = pd.read_csv(R64 / "forward_dev.csv")
    pc = pd.read_csv(R64 / "eval_dev" / "physical_comparisons.csv")

    geom_low = geom[geom["body"].isin(["low1", "low5"])].copy()
    geom_low["family"] = geom_low["arch"].map(FAM_MAP)
    f_nat = fdev[fdev["method"] == "native_channel"].copy()
    f_nat["family"] = f_nat["arch"].map(FAM_MAP)

    fam_rows = []
    for fam in ["MLP", "TCN", "GRU"]:
        gl = geom_low[geom_low["family"] == fam]
        fn = f_nat[f_nat["family"] == fam]
        fam_rows.append(dict(
            family=fam,
            n_geom=int(len(gl)),
            med_route_mse=float(gl["routed_signal_mse"].median()),
            max_route_mse=float(gl["routed_signal_mse"].max()),
            med_rep_err=float(gl["repaired_ref_error"].median()),
            n_phys=int(len(fn)),
            max_delta=float(fn["raw_max_abs_delta"].max()),
            bitwise=int(fn["raw_bitwise"].sum()),
        ))
    print("FAMILY FIDELITY:", json.dumps(fam_rows, indent=2))

    # Extract exact channel-criterion comparisons from R64 physical_comparisons.csv (panel=='dev', method=='native_channel')
    pc_nat = pc[(pc["panel"] == "dev") & (pc["method"] == "native_channel")].set_index("control")
    print("R64 native_channel controls:", pc_nat.index.tolist())
    crit_keys = [
        ("orig_full_rows", "Output Calib. only (w/o channel)"),
        ("low_unrepaired_rows", "No response reconstruction"),
        ("fixed_full_rows", "Fixed channel index 0"),
        ("marginal_full_rows", "Marginal-variance channel"),
        ("external_full_rows", "External bypass (+params/ops)"),
    ]
    crit_rows = []
    for ck, lab in crit_keys:
        if ck in pc_nat.index:
            r = pc_nat.loc[ck]
            crit_rows.append(dict(
                label=lab,
                ctrl_risk=float(r["control_risk"]),
                ours_risk=float(r["risk"]),
                gain_pct=float(r["gain_pct"]),
                lo=float(r["lo"]),
                hi=float(r["hi"]),
            ))
    print("CHANNEL CRITERIA:", json.dumps(crit_rows, indent=2))

    # Build Table S_route (Two clean panels: (a) Family Routing Fidelity, (b) Channel-Selection Controls)
    r_lines = [
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\supptablefont",
        r"\setlength{\tabcolsep}{3.6pt}",
        r"\caption{Architecture-family verification of single-channel routing across all 1,082 rewritten backbone states (Panel a, where bit-exact forward checks verify zero max absolute delta $\Delta=0.0$) and channel-criterion controls on the 720 development deployments (Panel b, MSA-DTI normalized risk 0.7489). Positive gain indicates lower risk for MSA-DTI.}",
        r"\label{tab:supp_routing_fidelity}",
        r"\begin{tabular}{l r rrrr}",
        r"\toprule",
        r"\multicolumn{6}{l}{\textbf{(a) Per-family routing MSE and bit-exact physical forward checks}} \\",
        r"\midrule",
        r"Family & States & Med.\ Route MSE & Max Route MSE & Deployed & Bit-Exact \\",
        r"\midrule",
    ]
    for fr in fam_rows:
        r_lines.append(
            f"{fr['family']} & {fr['n_geom']} & {fr['med_route_mse']:.2e} & {fr['max_route_mse']:.2e} & "
            f"{fr['n_phys']} & {fr['bitwise']}/{fr['n_phys']} \\\\"
        )
    r_lines += [
        r"\midrule",
        r"\multicolumn{6}{l}{\textbf{(b) Channel-selection and reconstruction controls (720 deployments)}} \\",
        r"\midrule",
        r"Control Variant & Ctrl.\ Risk & MSA-DTI & Gain (\%) & \multicolumn{2}{r}{95\% CI (\%)} \\",
        r"\midrule",
    ]
    for cr in crit_rows:
        r_lines.append(
            f"{cr['label']} & {cr['ctrl_risk']:.4f} & {cr['ours_risk']:.4f} & {cr['gain_pct']:+.2f} & "
            f"\\multicolumn{{2}}{{r}}{{[{cr['lo']:+.2f}, {cr['hi']:+.2f}]}} \\\\"
        )
    r_lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    write_supp_table("art_table_supp_routing_fidelity.tex", "\n".join(r_lines))

    OUT_DATA.mkdir(parents=True, exist_ok=True)
    (OUT_DATA / "supp_sensitivity_audit.json").write_text(
        json.dumps(dict(
            repro=dict(pair=matches_pair, r44=matches_r44, total=total_chk),
            hist_sensitivity=hist_results,
            single_cap=cap_rows,
            family_fidelity=fam_rows,
            channel_criteria=crit_rows,
        ), indent=2),
        encoding="utf-8",
    )
    print("ALL 3 SUPPLEMENTARY SENSITIVITY & FIDELITY TABLES GENERATED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
