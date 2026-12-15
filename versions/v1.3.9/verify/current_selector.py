"""Current selectors for the isolated source-training workspace."""

import numpy as np
import torch
from msa_dti_v13.selection import (
    optimistic_lower_bound_screen,
    select_candidate,
    select_multistep_candidate,
)
from msa_dti_v13.probes import compressed_directional_probe


def directional(c, pre, bank, env):
    scores = {}
    for j, i in enumerate(bank):
        net = env.source_model(c, i)
        with env.rt.candidate_backend_context(env.rt.ARCH[i], env.DEV, "gru-native"):
            pred = compressed_directional_probe(
                net,
                torch.as_tensor(pre["Xs"], device=env.DEV),
                torch.as_tensor(pre["ys"], device=env.DEV),
                pre["Xv"],
                lambda net, x: env.infer(net, x, i),
            )
        scores[j] = env.mse(pred, pre["yv"])
    return scores


def decide_current(c, order, history, shard, file, bank, scores, validation):
    if c["H"] == 4:
        # Training already ran the common Full-Val protocol for every candidate.
        # Only the three nominated validation values are exposed to this selector.
        result = select_multistep_candidate(scores, order, lambda j: validation[j], bank=bank)
        result["mode"] = "directional"
        result["probe_mse"] = {str(bank[j]): scores[j] for j in order}
        return result
    assert c["H"] == 1
    h = history(shard)
    with np.load(file) as z:
        loss = z["poly"][:, :3].sum(1)
        keep, _ = optimistic_lower_bound_screen(loss, h["b"], h["q"], order, h["k"], h["alpha"])
        x = z["x"].copy()
        x[[j for j in range(len(x)) if j not in keep]] = 0.0
        result = select_candidate(
            x,
            loss,
            z["feat"],
            h["x"],
            h["b"],
            h["q"],
            h["qold"],
            h["feat"],
            order,
            h["k"],
            h["alpha"],
            hist_loo_k=h["loo_k"],
            hist_loo_alpha=h["loo_alpha"],
        )
        result["mode"] = "historical"
        result["kept"] = [bank[j] for j in keep]
        return result
