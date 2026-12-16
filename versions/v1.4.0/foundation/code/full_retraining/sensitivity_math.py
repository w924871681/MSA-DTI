"""Original supplementary math; data and execution adapters are separate."""
from __future__ import annotations
from common import *
import itertools
BANK=FROZEN["candidate_bank"]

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
