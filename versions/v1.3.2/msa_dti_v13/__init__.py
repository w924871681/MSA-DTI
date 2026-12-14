"""MSA-DTI v1.3: Response-Guided Model Selection and Structure-Preserving Adaptation."""
from .config import (
    ARCHITECTURE_FAMILY,
    CANDIDATE_BANK,
    DEPLOYMENT_BUDGETS,
    FROZEN_HYPERPARAMETERS,
    HORIZON_SUPPORT_GRID,
    feasible_candidates,
    load_resource_profiles,
)
from .probes import (
    compressed_directional_probe,
    forward_jvp_batch,
    forward_eval_batch,
    per_sample_jacobian,
    support_jacobian_blocks,
    virtual_block_fast,
)
from .selection import (
    InsufficientHistoryError,
    InvalidSelectionInputError,
    NoFeasibleCandidateError,
    optimistic_lower_bound_screen,
    select_candidate,
    select_multistep_candidate,
)

__all__ = [
    "ARCHITECTURE_FAMILY",
    "CANDIDATE_BANK",
    "DEPLOYMENT_BUDGETS",
    "FROZEN_HYPERPARAMETERS",
    "HORIZON_SUPPORT_GRID",
    "InsufficientHistoryError",
    "InvalidSelectionInputError",
    "NoFeasibleCandidateError",
    "compressed_directional_probe",
    "feasible_candidates",
    "forward_eval_batch",
    "forward_jvp_batch",
    "load_resource_profiles",
    "optimistic_lower_bound_screen",
    "per_sample_jacobian",
    "select_candidate",
    "select_multistep_candidate",
    "support_jacobian_blocks",
    "virtual_block_fast",
]
