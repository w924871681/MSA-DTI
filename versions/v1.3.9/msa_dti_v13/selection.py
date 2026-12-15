"""Horizon-Aware Response-Guided Model Selection (RGMS) for MSA-DTI v1.3.

Provides:
  1. Exact historical optimistic lower-bound pre-screening (`optimistic_lower_bound_screen`)
     that prunes candidates provably unable to overtake the dynamic anchor in Stage A or
     enter the Stage B reachable set R_c, with zero change to the final decision.
  2. Exact two-stage RGMS (`select_candidate`) for single-step forecasting (H = 1).
  3. Compressed probe shortlist + validation verification (`select_multistep_candidate`)
     for multi-step forecasting (H = 4).
"""
from __future__ import annotations

import itertools
import math
from typing import Callable, Sequence

import numpy as np

from .config import CANDIDATE_BANK


class NoFeasibleCandidateError(ValueError):
    """Q_c^fea is empty, so no compliant model can be instantiated."""


class InsufficientHistoryError(ValueError):
    """Complete two-stage RGMS requires at least two historical centers."""


class InvalidSelectionInputError(ValueError):
    """Input arrays or settings violate the documented selection contract."""


def _finite(name: str, value, shape: tuple[int, ...] | None = None) -> np.ndarray:
    arr = np.asarray(value, dtype=np.float64)
    if shape is not None and arr.shape != shape:
        raise InvalidSelectionInputError(f"{name}: expected shape {shape}, got {arr.shape}")
    if arr.size == 0:
        raise InvalidSelectionInputError(f"{name}: empty array")
    if not np.isfinite(arr).all():
        raise InvalidSelectionInputError(f"{name}: non-finite values")
    return arr


def optimistic_lower_bound_screen(
    target_lin_losses: np.ndarray,
    hist_lin_losses: np.ndarray,
    hist_true_losses: np.ndarray,
    feasible_order: Sequence[int],
    k: int,
    alpha: float,
    tol: float = 1e-10,
) -> tuple[list[int], int]:
    """Exact pre-screening before full 17-D response feature extraction.

    Given feasible candidate losses J_c^lin(q) and historical estimation residuals
    b_v(q) = J_v^true(q) - J_v^lin(q), the dynamic anchor a = argmin_{q in Q^fea} J_c^lin(q)
    receives zero relative correction. Any feasible candidate q whose best-case k-neighbor
    calibrated score exceeds J_c^lin(a) can neither beat a in Stage A nor enter the
    Stage B reachable set R_c, so its tangent response features need not be computed.
    """
    lin = np.asarray(target_lin_losses, dtype=np.float64)
    bias = np.asarray(hist_true_losses, dtype=np.float64) - np.asarray(hist_lin_losses, dtype=np.float64)
    order = [int(j) for j in feasible_order]
    if not order:
        raise NoFeasibleCandidateError("Empty deployment-feasible set; instantiation terminates.")
    anchor = order[int(np.argmin(lin[order]))]
    k_eff = min(int(k), len(bias))
    rel_bias = float(alpha) * (bias - bias[:, anchor : anchor + 1])
    optimistic = lin + np.sort(rel_bias, axis=0)[:k_eff].mean(axis=0)
    kept = [j for j in order if optimistic[j] <= lin[anchor] + tol]
    if anchor not in kept:
        kept.insert(0, anchor)
    return kept, anchor


def center_scale(
    lin_losses: np.ndarray,
    feasible_order: Sequence[int],
    floor: float = 1e-12,
) -> float:
    feas = np.asarray(feasible_order, dtype=int)
    if feas.size == 0:
        raise NoFeasibleCandidateError("Empty deployment-feasible set; instantiation terminates.")
    vals = np.asarray(lin_losses, dtype=np.float64)[feas]
    if not np.isfinite(vals).all():
        raise InvalidSelectionInputError("lin_losses: non-finite feasible value")
    return max(float(np.median(vals)), float(floor))


def history_reference_scale(
    hist_true_losses: np.ndarray,
    hist_ref_scores: np.ndarray,
    feasible_order: Sequence[int],
    floor: float = 1e-8,
) -> float:
    q = np.asarray(hist_true_losses, dtype=np.float64)
    ref = np.asarray(hist_ref_scores, dtype=np.float64)
    order = np.asarray(feasible_order, dtype=int)
    if order.size == 0:
        raise NoFeasibleCandidateError("Empty deployment-feasible set; instantiation terminates.")
    picks = order[np.argmin(ref[:, order], axis=1)]
    chosen_losses = q[np.arange(len(q)), picks]
    return max(float(floor), float(chosen_losses.mean()))


def anchor_pair_features(
    z: np.ndarray,
    lin_losses: np.ndarray,
    anchor_idx: int,
    c_b: float,
) -> np.ndarray:
    z_a = z[..., anchor_idx : anchor_idx + 1, :]
    b_a = lin_losses[..., anchor_idx : anchor_idx + 1]
    return np.concatenate(
        (
            (z + z_a) / 2.0,
            z - z_a,
            ((lin_losses - b_a) / c_b)[..., None],
        ),
        axis=-1,
    )


def calibrated_scores(
    target_feat17: np.ndarray,
    target_lin_losses: np.ndarray,
    hist_feat17: np.ndarray,
    hist_lin_losses: np.ndarray,
    hist_true_losses: np.ndarray,
    hist_ref_scores: np.ndarray,
    feasible_order: Sequence[int],
    k: int,
    alpha: float,
) -> tuple[np.ndarray, int, np.ndarray, float]:
    x_t = np.asarray(target_feat17, dtype=np.float64)
    b_t = np.asarray(target_lin_losses, dtype=np.float64)
    x_h = np.asarray(hist_feat17, dtype=np.float64)
    b_h = np.asarray(hist_lin_losses, dtype=np.float64)
    q_h = np.asarray(hist_true_losses, dtype=np.float64)
    order = np.asarray(feasible_order, dtype=int)

    n_hist = len(x_h)
    if n_hist < 1:
        raise InsufficientHistoryError("Stage A requires at least one historical center.")
    if int(k) < 1:
        raise InvalidSelectionInputError(f"k must be a positive integer, got {k!r}")
    if order.size == 0:
        raise NoFeasibleCandidateError("Empty deployment-feasible set; instantiation terminates.")

    k_eff = min(int(k), n_hist)
    mu = x_h.mean(axis=(0, 1))
    sd = np.maximum(x_h.std(axis=(0, 1)), 1e-8)
    z_h = np.clip((x_h - mu) / sd, -5.0, 5.0)
    z_t = np.clip((x_t - mu) / sd, -5.0, 5.0)

    c_b = history_reference_scale(q_h, hist_ref_scores, order)
    anchor_idx = int(order[int(np.argmin(b_t[order]))])

    u_t = anchor_pair_features(z_t, b_t, anchor_idx, c_b)
    u_h = anchor_pair_features(z_h, b_h, anchor_idx, c_b)

    d0 = np.mean((u_t[None, :, :17] - u_h[:, :, :17]) ** 2, axis=-1)
    d1 = np.mean((u_t[None, :, 17:34] - u_h[:, :, 17:34]) ** 2, axis=-1)
    d2 = (u_t[None, :, 34] - u_h[:, :, 34]) ** 2
    dist = (17.0 * d0 + 17.0 * d1 + d2) / 35.0

    near_idx = np.argsort(dist, axis=0, kind="stable")[:k_eff]
    resid = q_h - b_h
    rel_resid = (resid - resid[:, anchor_idx : anchor_idx + 1]) / c_b
    corr = c_b * np.take_along_axis(rel_resid, near_idx, axis=0).mean(axis=0)
    calibrated = b_t + float(alpha) * corr
    return calibrated, anchor_idx, near_idx, c_b


def reachable_set(
    target_lin_losses: np.ndarray,
    base_scores: np.ndarray,
    hist_lin_losses: np.ndarray,
    hist_true_losses: np.ndarray,
    feasible_order: Sequence[int],
    anchor_idx: int,
    near_idx: np.ndarray,
    k: int,
    alpha: float,
) -> list[int]:
    b_t = np.asarray(target_lin_losses, dtype=np.float64)
    base = np.asarray(base_scores, dtype=np.float64)
    b_h = np.asarray(hist_lin_losses, dtype=np.float64)
    q_h = np.asarray(hist_true_losses, dtype=np.float64)
    order = np.asarray(feasible_order, dtype=int)
    n_hist = len(q_h)
    k_eff = min(int(k), n_hist)

    orig = int(order[int(np.argmin(base[order]))])
    possible = {orig}
    combos = np.array(list(itertools.combinations(range(n_hist), k_eff)), dtype=int)
    bias = q_h - b_h
    order_list = [int(i) for i in order]

    for pos, m in enumerate(order_list):
        if m == anchor_idx:
            continue
        available = order[order != m]
        rival = int(available[int(np.argmin(base[available]))])
        rival_pos = order_list.index(rival)
        vals = b_t[m] + float(alpha) * (bias[:, m] - bias[:, anchor_idx])[combos].mean(axis=1)
        match = np.all(combos == np.sort(near_idx[:, m]), axis=1)
        vals[match] = base[m]
        wins = (vals < base[rival]) | ((vals == base[rival]) & (pos < rival_pos))
        possible.update(int(x) for x in np.unique(np.where(wins, m, rival)))

    return [orig] + [m for m in order_list if m in possible and m != orig]


def build_node_features(
    lin_losses: np.ndarray,
    cal_scores: np.ndarray,
    block_features: np.ndarray,
    feasible_order: Sequence[int],
) -> tuple[np.ndarray, float]:
    s_c = center_scale(lin_losses, feasible_order)
    node = np.column_stack((-np.asarray(cal_scores, dtype=np.float64), np.asarray(block_features, dtype=np.float64))) / s_c
    return node, s_c


def pairwise_direct_margins(
    target_node: np.ndarray,
    hist_nodes: np.ndarray,
    hist_true_losses: np.ndarray,
    hist_scales: np.ndarray,
    sorted_feasible_idx: Sequence[int],
    k: int,
) -> np.ndarray:
    ids = np.asarray(sorted_feasible_idx, dtype=int)
    n_feas = len(ids)
    if n_feas == 0:
        raise NoFeasibleCandidateError("Empty deployment-feasible set; instantiation terminates.")
    if n_feas == 1:
        return np.zeros((1, 1), dtype=np.float64)
    iu, iv = np.triu_indices(n_feas, 1)
    left, right = ids[iu], ids[iv]

    x_hist = np.asarray(hist_nodes, dtype=np.float64)
    q_hist = np.asarray(hist_true_losses, dtype=np.float64)
    s_hist = np.asarray(hist_scales, dtype=np.float64)
    x_t = np.asarray(target_node, dtype=np.float64)

    train = x_hist[:, left, :] - x_hist[:, right, :]
    labels = (q_hist[:, right] - q_hist[:, left]) / s_hist[:, None]
    target_pair = x_t[left, :] - x_t[right, :]

    mu = train.mean(axis=0)
    sd = train.std(axis=0)
    sd = np.where(sd > 1e-10, sd, 1.0)
    z = (train - mu) / sd
    t = (target_pair - mu) / sd
    resid = labels - train[:, :, 0]

    delta = np.abs(z - t)
    dist = delta[:, :, 0] + delta[:, :, 1:5].mean(axis=2) + delta[:, :, 5:].mean(axis=2)

    k_eff = min(int(k), len(train))
    ix = np.argsort(dist, axis=0, kind="stable")[:k_eff]
    est = target_pair[:, 0] + np.take_along_axis(resid, ix, axis=0).mean(axis=0)

    matrix = np.zeros((n_feas, n_feas), dtype=np.float64)
    matrix[iu, iv] = est
    matrix[iv, iu] = -est
    return matrix


def consensus_scores(margin_matrix: np.ndarray, candidate_positions: Sequence[int]) -> np.ndarray:
    pos = np.asarray(candidate_positions, dtype=int)
    return np.asarray(margin_matrix, dtype=np.float64)[np.ix_(pos, pos)].mean(axis=1)


def guarded_replacement(initial_cand: int, consensus_cand: int, direct_margin: float) -> int:
    if consensus_cand != initial_cand and float(direct_margin) > 0.0:
        return int(consensus_cand)
    return int(initial_cand)


def select_candidate(
    target_feat17: np.ndarray,
    target_lin_losses: np.ndarray,
    target_block_features: np.ndarray,
    hist_feat17: np.ndarray,
    hist_lin_losses: np.ndarray,
    hist_true_losses: np.ndarray,
    hist_ref_scores: np.ndarray,
    hist_block_features: np.ndarray,
    feasible_order: Sequence[int],
    k: int,
    alpha: float,
    hist_loo_k: Sequence[int] | None = None,
    hist_loo_alpha: Sequence[float] | None = None,
    bank: Sequence[int] = CANDIDATE_BANK,
) -> dict:
    """Execute complete two-stage RGMS selection for single-step forecasting (H = 1)."""
    order = [int(i) for i in feasible_order]
    if not order:
        raise NoFeasibleCandidateError("Empty deployment-feasible set; instantiation terminates.")
    n_hist = len(hist_feat17)
    if n_hist < 2:
        raise InsufficientHistoryError("Two-stage RGMS requires at least two historical centers.")
    loo_k = [int(k)] * n_hist if hist_loo_k is None else [int(v) for v in hist_loo_k]
    loo_a = [float(alpha)] * n_hist if hist_loo_alpha is None else [float(v) for v in hist_loo_alpha]

    cal_t, anchor_idx, near_idx, c_b = calibrated_scores(
        target_feat17,
        target_lin_losses,
        hist_feat17,
        hist_lin_losses,
        hist_true_losses,
        hist_ref_scores,
        order,
        k=k,
        alpha=alpha,
    )
    orig_idx = int(order[int(np.argmin(cal_t[order]))])

    r_c = reachable_set(
        target_lin_losses,
        cal_t,
        hist_lin_losses,
        hist_true_losses,
        order,
        anchor_idx,
        near_idx,
        k=k,
        alpha=alpha,
    )

    if len(r_c) == 1:
        s_t = center_scale(target_lin_losses, order)
        return {
            "anchor_idx": anchor_idx,
            "anchor_arch": int(bank[anchor_idx]),
            "initial_idx": orig_idx,
            "initial_arch": int(bank[orig_idx]),
            "reachable_idx": r_c,
            "reachable_archs": [int(bank[i]) for i in r_c],
            "consensus_idx": orig_idx,
            "consensus_arch": int(bank[orig_idx]),
            "direct_margin": 0.0,
            "selected_idx": orig_idx,
            "selected_arch": int(bank[orig_idx]),
            "calibrated_scores": cal_t,
            "center_scale": s_t,
            "history_scale": c_b,
        }

    hist_nodes = []
    hist_scales = []
    for h in range(n_hist):
        rest = [i for i in range(n_hist) if i != h]
        cal_h, _, _, _ = calibrated_scores(
            hist_feat17[h],
            hist_lin_losses[h],
            hist_feat17[rest],
            hist_lin_losses[rest],
            hist_true_losses[rest],
            hist_ref_scores[rest],
            order,
            k=loo_k[h],
            alpha=loo_a[h],
        )
        node_h, s_h = build_node_features(hist_lin_losses[h], cal_h, hist_block_features[h], order)
        hist_nodes.append(node_h)
        hist_scales.append(s_h)

    node_t, s_t = build_node_features(target_lin_losses, cal_t, target_block_features, order)
    sorted_feas = sorted(order, key=lambda idx: int(bank[idx]))

    margin_matrix = pairwise_direct_margins(
        node_t,
        np.stack(hist_nodes),
        hist_true_losses,
        np.asarray(hist_scales, dtype=np.float64),
        sorted_feas,
        k=k,
    )

    r_pos = [sorted_feas.index(i) for i in r_c]
    c_scores = consensus_scores(margin_matrix, r_pos)
    top_idx = r_c[int(np.flatnonzero(c_scores >= c_scores.max() - 1e-12)[0])]
    direct_margin = (
        float(margin_matrix[sorted_feas.index(top_idx), sorted_feas.index(orig_idx)])
        if top_idx != orig_idx
        else 0.0
    )
    final_idx = guarded_replacement(orig_idx, top_idx, direct_margin)
    return {
        "anchor_idx": anchor_idx,
        "anchor_arch": int(bank[anchor_idx]),
        "initial_idx": orig_idx,
        "initial_arch": int(bank[orig_idx]),
        "reachable_idx": r_c,
        "reachable_archs": [int(bank[i]) for i in r_c],
        "consensus_idx": top_idx,
        "consensus_arch": int(bank[top_idx]),
        "direct_margin": direct_margin,
        "selected_idx": final_idx,
        "selected_arch": int(bank[final_idx]),
        "calibrated_scores": cal_t,
        "center_scale": s_t,
        "history_scale": c_b,
        "consensus_scores": c_scores,
        "margin_matrix": margin_matrix,
    }


def select_multistep_candidate(
    probe_scores: dict[int, float],
    feasible_order: Sequence[int],
    verify_fn: Callable[[int], float],
    shortlist_k: int = 3,
    bank: Sequence[int] = CANDIDATE_BANK,
) -> dict:
    """Multi-step (H = 4) selection: compressed probe top-k nomination + validation verification.

    Parameters
    ----------
    probe_scores : dict[int, float]
        Compressed directional probe validation MSE keyed by bank index j.
    feasible_order : Sequence[int]
        Budget-feasible bank indices in deterministic resource tie-break order.
    verify_fn : Callable[[int], float]
        Evaluates standard 50-step SGD validation MSE for one shortlisted bank index j.
    shortlist_k : int
        Number of top probe nominees to verify (default: 3).
    """
    order = [int(j) for j in feasible_order]
    if not order:
        raise NoFeasibleCandidateError("Empty deployment-feasible set; instantiation terminates.")
    rank_pos = {j: pos for pos, j in enumerate(order)}
    shortlist = sorted(order, key=lambda j: (float(probe_scores[j]), rank_pos[j]))[: int(shortlist_k)]
    verified = {j: float(verify_fn(j)) for j in shortlist}
    best_idx = min(shortlist, key=lambda j: (verified[j], rank_pos[j]))
    return {
        "shortlist_idx": shortlist,
        "shortlist_archs": [int(bank[j]) for j in shortlist],
        "verified_val_mse": {int(bank[j]): verified[j] for j in shortlist},
        "selected_idx": best_idx,
        "selected_arch": int(bank[best_idx]),
    }
