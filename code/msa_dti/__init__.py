"""MSA-DTI: Response-Guided Model Selection and Structure-Preserving Adaptation
for Few-Shot Digital Twin Instantiation.

The SPA symbols are imported lazily so that the frozen-table and RGMS checks do
not require PyTorch.  Accessing any of them triggers ``msa_dti.adaptation``.
"""
from importlib import import_module

from .config import (
    CANDIDATE_BANK,
    ARCHITECTURE_FAMILY,
    DEPLOYMENT_BUDGETS,
    HORIZON_SUPPORT_GRID,
    FROZEN_HYPERPARAMETERS,
    feasible_candidates,
)
from .selection import (
    center_scale,
    history_reference_scale,
    anchor_pair_features,
    calibrated_scores,
    reachable_set,
    build_node_features,
    pairwise_direct_margins,
    consensus_scores,
    guarded_replacement,
    select_candidate,
)

_ADAPTATION_NAMES = (
    "causal_load_summaries",
    "early_stop_base02",
    "extract_hidden_and_pred",
    "fit_initial_readout_r62",
    "r63_native_proposals",
    "channel_importance",
    "routable_channels",
    "topology_signature",
    "rewrite_single_channel",
    "reconstruct_response",
    "multi_scale_calibration",
    "adapt_model_spa",
)

__all__ = [
    "CANDIDATE_BANK",
    "ARCHITECTURE_FAMILY",
    "DEPLOYMENT_BUDGETS",
    "HORIZON_SUPPORT_GRID",
    "FROZEN_HYPERPARAMETERS",
    "feasible_candidates",
    "center_scale",
    "history_reference_scale",
    "anchor_pair_features",
    "calibrated_scores",
    "reachable_set",
    "build_node_features",
    "pairwise_direct_margins",
    "consensus_scores",
    "guarded_replacement",
    "select_candidate",
    *_ADAPTATION_NAMES,
]


def __getattr__(name):
    if name in _ADAPTATION_NAMES:
        value = getattr(import_module(".adaptation", __name__), name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(__all__)