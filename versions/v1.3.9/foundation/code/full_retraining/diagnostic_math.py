"""Original diagnostic fitting equations with fresh-checkpoint readers and separate evaluation."""
from __future__ import annotations
from common import *
import sys
from msa_dti.adaptation import adapt_model_spa,causal_load_summaries,clone_state_dict,early_stop_base02,extract_hidden_and_pred,equal_midpoint_state
from msa_dti.config import ARCHITECTURE_FAMILY,CANDIDATE_BANK
from msa_dti.selection import select_candidate
DEVICE=DEV
cc=sys.modules[__name__]
SELECTORS=("Zero-step-Val","Full-Val","MSA-DTI","Fixed-R44")
EARLY_ORDER=("b50","b25","b10","bW","a0")
RIDGE_GRID=(1e-4,1e-3,1e-2,.1,1.,10.,100.,1000.)
def load_source_state(horizon,arch_id):
    obj=torch.load(source_path(horizon,arch_id),map_location='cpu',weights_only=False)
    assert obj['source_only'] and obj['updates']==2000
    return obj['state_dict']

def spec_weights_kmeans(xv: np.ndarray, yv: np.ndarray, seed: int, n_clusters: int = 50) -> dict:
    import sklearn
    assert sklearn.__version__ == '1.6.1', 'Reduced-validation diagnostic requires its original scikit-learn 1.6.1'
    from sklearn.cluster import MiniBatchKMeans
    flat = xv.reshape(len(xv), -1).astype(np.float32)
    k_cl = min(int(n_clusters), len(flat))
    km = MiniBatchKMeans(n_clusters=k_cl, random_state=int(seed), n_init=3, batch_size=256, max_iter=50)
    labels = km.fit_predict(flat)
    idx, beta = [], []
    for j in range(k_cl):
        hit = np.flatnonzero(labels == j)
        if len(hit):
            d = np.square(flat[hit] - km.cluster_centers_[j]).sum(1)
            idx.append(int(hit[np.argmin(d)]))
            beta.append(len(hit) / len(flat))
    idx_arr = np.asarray(idx, dtype=np.int64)
    return dict(indices=idx_arr, beta=np.asarray(beta, dtype=np.float32), y=yv[idx_arr])

def infer_model(model: torch.nn.Module, x_np_or_t, arch_id: int, dev: torch.device = DEVICE, batch_size: int = 256) -> np.ndarray:
    x_t = x_np_or_t if isinstance(x_np_or_t, torch.Tensor) else torch.as_tensor(x_np_or_t, dtype=torch.float32, device=dev)
    model.eval()
    outs = []
    with rt.candidate_backend_context(rt.ARCH[arch_id], dev, "gru-native"), torch.no_grad():
        for s in range(0, len(x_t), batch_size):
            outs.append(model(x_t[s : s + batch_size]).detach().cpu().numpy())
    return np.concatenate(outs, axis=0)

def run_sgd_trajectory(
    arch_id: int,
    horizon: int,
    seed: int,
    xs_t: torch.Tensor,
    ys_t: torch.Tensor,
    lr: float = 0.01,
    steps: int = 50,
    grad_clip: float = 1.0,
    save_steps: tuple[int, ...] = (50,),
    dev: torch.device = DEVICE,
) -> tuple[torch.nn.Module, dict[int, dict[str, torch.Tensor]]]:
    sd0 = load_source_state(horizon, arch_id)
    model = rt.build(arch_id, horizon, sd0, seed).to(dev)
    snaps: dict[int, dict[str, torch.Tensor]] = {}
    if 0 in save_steps:
        snaps[0] = clone_state_dict(model)
    with rt.candidate_backend_context(rt.ARCH[arch_id], dev, "gru-native"):
        torch.manual_seed(int(seed))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(seed))
        opt = torch.optim.SGD(model.parameters(), lr=float(lr))
        for step_idx in range(1, int(steps) + 1):
            model.train()
            opt.zero_grad(set_to_none=True)
            loss = ((model(xs_t) - ys_t) ** 2).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip), error_if_nonfinite=True)
            opt.step()
            if step_idx in save_steps:
                snaps[step_idx] = clone_state_dict(model)
    return model, snaps

def choose_feasible_argmin(scores: np.ndarray, feas_order: list[int], bank=CANDIDATE_BANK) -> int:
    best_pos = int(np.argmin(np.asarray(scores, dtype=np.float64)[feas_order]))
    return int(bank[feas_order[best_pos]])

def fit_standalone_cpu_menu(us: np.ndarray, uv: np.ndarray, ys: np.ndarray, yv: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """Exact R64/R119 Standalone-CPU predictor menu."""
    H = ys.shape[1]
    rows, names = [], []
    sx = np.column_stack((us, np.ones(len(us))))
    vx = np.column_stack((uv, np.ones(len(uv))))
    for label, j in [("last", 0), ("mean5", 1), ("mean20", 2), ("mean96", 3), ("support_mean", None)]:
        ref = np.zeros((H, 5))
        if j is None:
            ref[:, -1] = ys.mean(axis=0)
        else:
            ref[:, j] = 1.0
        rows.append(ref)
        names.append(label)
        zz = sx @ ref.T
        res = ys - zz
        ss = np.maximum(uv.std(axis=0), 1e-6)
        mu = us.mean(axis=0)
        x = (us - mu) / ss
        for lam in (0.01, 0.1, 1.0, 10.0, 100.0):
            coef = np.linalg.solve(
                x.T @ x / len(us) + lam * np.eye(4),
                x.T @ (res - res.mean(axis=0)) / len(us),
            ) / ss[:, None]
            h = ref.copy()
            h[:, :4] += coef.T
            h[:, -1] += res.mean(axis=0) - mu @ coef
            rows.append(h)
            names.append(f"{label}_ridge{lam}")
    for a in range(3):
        for b in range(a + 1, 4):
            for eta in (0.0, 0.25, 0.5, 0.75, 1.0, 1.25):
                q = np.zeros((H, 5))
                q[:, a] = eta
                q[:, b] = 1.0 - eta
                rows.append(q)
                names.append(f"level{a}_{b}_{eta}")
                q2 = q.copy()
                q2[:, -1] += ys.mean(axis=0) - (sx @ q2.T).mean(axis=0)
                rows.append(q2)
                names.append(f"shift{a}_{b}_{eta}")
    par = np.stack(rows)
    costs = np.stack([np.square(vx @ q.T - yv).mean(axis=0) for q in rows])
    idx = (costs <= costs.min(axis=0) + 1e-14).argmax(axis=0)
    chosen = par[idx, np.arange(H)].astype(np.float64)
    return chosen, [names[k] for k in idx]

def score_validation_slice(bank, prefix_desc, xv, yv, start, horizon, seed, clusters, fixed_representatives=None):
    """Recompute the NTK-Q scale, adaptive response descriptors, and chronological losses."""
    cluster = fixed_representatives
    if cluster is None:
        cluster = cc.spec_weights_kmeans(xv, yv, seed=seed, n_clusters=clusters)
    ix = cluster["indices"]
    weights = np.repeat(cluster["beta"].astype(np.float64) / horizon, horizon)
    truth = yv.astype(np.float64)
    selected_truth = truth[ix].reshape(-1)
    first_order = [
        float(np.sum(weights * np.square(
            selected_truth - source[start:][ix].reshape(-1) - ntk[start:][ix].reshape(-1)
        )))
        for source, ntk, _, _, _ in bank
    ]
    scale = max(float(np.median(first_order)), 1e-8)
    blocks = np.array_split(np.arange(len(truth)), 4)
    assert len(ix) and min(map(len, blocks)) > 0
    x, j_lin, block_features, zero_loss, full_loss = [], [], [], [], []
    for signals, desc_ref in zip(bank, prefix_desc, strict=True):
        source, ntk, end, joint, ft = (a[start:] for a in signals)
        source_err = truth - source
        residual = source_err - ntk
        d_joint = joint - ntk
        d_end = end - ntk
        coeff = np.array([
            np.mean(np.square(residual)),
            -2.0 * np.mean(residual * d_joint),
            np.mean(np.square(d_joint)),
            -2.0 * np.mean(residual * d_end),
            np.mean(np.square(d_end)),
        ])
        # Frozen full-V columns 0:5 and 10:12 depend only on support/model,
        # so these are the only full-V descriptor columns reused.
        descriptor = np.r_[
            desc_ref[:5], source_err.mean(), source_err.std(), np.sqrt(np.mean(np.square(source_err))),
            source.mean(), source.std(), desc_ref[10:12],
        ]
        x.append(np.r_[descriptor, np.arcsinh(coeff / scale)])
        j_lin.append(coeff[:3].sum())
        before = np.square(source_err).mean(axis=1)
        after = np.square(source + joint - truth).mean(axis=1)
        b_loss = np.array([float(before[g].mean()) for g in blocks])
        a_loss = np.array([float(after[g].mean()) for g in blocks])
        block_features.append(np.r_[-a_loss, b_loss - a_loss])
        zero_loss.append(float(before.mean()))
        full_loss.append(float(np.square(ft - truth).mean()))
    return dict(
        features=np.asarray(x), linear=np.asarray(j_lin), block=np.asarray(block_features),
        zero=np.asarray(zero_loss), full=np.asarray(full_loss), nonempty_clusters=len(ix),
        block_sizes=[len(g) for g in blocks],
    )

def decision_policies(score, donors, feasible, fixed_arch):
    choice = cc.select_candidate(
        score["features"], score["linear"], score["block"],
        donors["C_x"], donors["C_b"], donors["C_q"], donors["C_qold"], donors["C_feat"],
        feasible, k=donors["final_k"], alpha=donors["final_alpha"],
        hist_loo_k=donors["loo_k"], hist_loo_alpha=donors["loo_alpha"],
    )
    return dict(zip(SELECTORS, (
        cc.choose_feasible_argmin(score["zero"], feasible),
        cc.choose_feasible_argmin(score["full"], feasible),
        int(choice["selected_arch"]),
        fixed_arch,
    ), strict=True))

def prepare_adaptation(arch, horizon, seed, xs, ys):
    """Reuse exactly the same support-only training states for every V of this task."""
    _, std = cc.run_sgd_trajectory(arch, horizon, seed, xs, ys, lr=0.01, save_steps=(50,))
    model, states = cc.run_sgd_trajectory(arch, horizon, seed, xs, ys, lr=0.02, save_steps=(0, 10, 25, 50))
    early = {f"b{s}": states[s] for s in (10, 25, 50)}
    early["a0"] = cc.load_source_state(horizon, arch)
    early["bW"] = equal_midpoint_state(early["a0"], early["b50"])
    return model, std[50], early

def choose_spa(model, early, arch, xv, yv, xs, ys):
    """Exact R64 early-state tie order, followed by adaptation on only this slice."""
    dtype = torch.float32
    view = torch.as_tensor(xv, dtype=dtype, device=cc.DEVICE)
    truth = yv.astype(np.float64)
    with cc.rt.candidate_backend_context(cc.rt.ARCH[arch], cc.DEVICE, "gru-native"):
        losses = {}
        for name in EARLY_ORDER:
            model.load_state_dict(early[name], strict=True)
            _, _, prediction, _, _ = cc.extract_hidden_and_pred(model, view)
            losses[name] = float(np.square(prediction.astype(np.float64) - truth).mean())
        score_min = min(losses.values())
        best = next(name for name in EARLY_ORDER if losses[name] <= score_min + 1e-14)
        adapt = cc.adapt_model_spa(
            model, cc.ARCHITECTURE_FAMILY[arch], early[best], xs, ys, xv, yv, device=cc.DEVICE
        )
    if not adapt["topology_invariant"]:
        raise ValueError(f"SPA topology changed at architecture A{arch}")
    return adapt["deployed_state_dict"], best, adapt["selected_body"]

def fit_ridge_val_select(X_tr: np.ndarray, y_tr: np.ndarray, X_iv: np.ndarray, y_iv: np.ndarray, X_fut: np.ndarray):
    """Standardized ridge regression with per-horizon lambda selected strictly on internal val."""
    H = y_tr.shape[1]
    d = X_tr.shape[1]
    mu = X_tr.mean(axis=0)
    sd = np.maximum(X_tr.std(axis=0), 1e-6)
    Z_tr = (X_tr - mu) / sd
    Z_iv = (X_iv - mu) / sd
    y_mu = y_tr.mean(axis=0)
    y_tr_c = y_tr - y_mu

    gram = (Z_tr.T @ Z_tr) / len(Z_tr)
    rhs = (Z_tr.T @ y_tr_c) / len(Z_tr)
    eye = np.eye(d, dtype=np.float64)

    best_lam = [None] * H
    best_mse = [1e30] * H
    best_w = np.zeros((H, d), dtype=np.float64)
    for lam in RIDGE_GRID:
        W = np.linalg.solve(gram + lam * eye, rhs)  # (d, H)
        pred_iv = Z_iv @ W + y_mu
        mses = np.square(pred_iv - y_iv).mean(axis=0)
        for h in range(H):
            if float(mses[h]) < best_mse[h] - 1e-14:
                best_mse[h] = float(mses[h])
                best_lam[h] = lam
                best_w[h] = W[:, h]
    return dict(mu=mu, sd=sd, weights=best_w, intercept=y_mu, penalties=best_lam)

def fit_a2_budgets_on_arch(arch_id: int, H: int, seed: int, X_tr: np.ndarray, y_tr: np.ndarray, X_iv: np.ndarray, y_iv: np.ndarray, X_fut: np.ndarray, y_fut: np.ndarray):
    """Run the 3 pre-registered full-prefix FT budgets on one architecture."""
    sd0 = cc.load_source_state(H, arch_id)
    xtr_t = torch.as_tensor(X_tr, dtype=torch.float32, device=cc.DEVICE)
    ytr_t = torch.as_tensor(y_tr, dtype=torch.float32, device=cc.DEVICE)
    xiv_t = torch.as_tensor(X_iv, dtype=torch.float32, device=cc.DEVICE)
    yiv64 = y_iv.astype(np.float64)

    # Budget 1 & 2: Matched 50 full-batch SGD steps (lr=0.01, clip=1.0), evaluating step 50 and early-stop in {0,10,25,50}
    model = cc.rt.build(arch_id, H, sd0, seed).to(cc.DEVICE)
    snaps = {0: cc.clone_state_dict(model)}
    with cc.rt.candidate_backend_context(cc.rt.ARCH[arch_id], cc.DEVICE, "gru-native"):
        torch.manual_seed(int(seed))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(seed))
        opt = torch.optim.SGD(model.parameters(), lr=0.01)
        for st in range(1, 51):
            model.train()
            opt.zero_grad(set_to_none=True)
            loss = ((model(xtr_t) - ytr_t) ** 2).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            if st in (10, 25, 50):
                snaps[st] = cc.clone_state_dict(model)

        # Step 50
        model.load_state_dict(snaps[50], strict=True)
        m_sgd50 = cc.clone_state_dict(model)

        # Internal-val early stop over {50, 25, 10, 0}
        best_st, best_iv = 50, 1e30
        for st in (50, 25, 10, 0):
            model.load_state_dict(snaps[st], strict=True)
            iv_mse = float(np.square(cc.infer_model(model, xiv_t, arch_id).astype(np.float64) - yiv64).mean())
            if iv_mse < best_iv - 1e-14:
                best_iv, best_st = iv_mse, st
        model.load_state_dict(snaps[best_st], strict=True)
        m_sgd50_es = cc.clone_state_dict(model)

        # Budget 3 (Higher-budget diagnostic): Adam lr=0.001, batch=64, up to 20 epochs, internal-val early stopping
        model.load_state_dict(sd0, strict=True)
        torch.manual_seed(int(seed))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(seed))
        rng = np.random.default_rng(int(seed))
        opt_a = torch.optim.Adam(model.parameters(), lr=0.001)
        best_ep, best_ep_iv = 0, float(np.square(cc.infer_model(model, xiv_t, arch_id).astype(np.float64) - yiv64).mean())
        best_ep_sd = cc.clone_state_dict(model)
        n_tr = len(X_tr)
        for ep in range(1, 21):
            perm = rng.permutation(n_tr)
            model.train()
            for s_i in range(0, n_tr, 64):
                b_ix = perm[s_i : s_i + 64]
                opt_a.zero_grad(set_to_none=True)
                loss = ((model(xtr_t[b_ix]) - ytr_t[b_ix]) ** 2).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                opt_a.step()
            iv_mse = float(np.square(cc.infer_model(model, xiv_t, arch_id).astype(np.float64) - yiv64).mean())
            if iv_mse < best_ep_iv - 1e-14:
                best_ep_iv = iv_mse
                best_ep = ep
                best_ep_sd = cc.clone_state_dict(model)
        model.load_state_dict(best_ep_sd, strict=True)
        m_adam = cc.clone_state_dict(model)

    return dict(
        sgd50=m_sgd50,
        sgd50_es=m_sgd50_es,
        sgd50_best_step=best_st,
        adam20_es=m_adam,
        adam20_best_ep=best_ep,
    )
