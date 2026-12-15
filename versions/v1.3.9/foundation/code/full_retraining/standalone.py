from common import *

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