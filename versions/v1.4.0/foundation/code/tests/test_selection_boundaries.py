"""Boundary tests for the frozen RGMS implementation (C06).

These tests exercise documented edge cases only.  They do not modify frozen
hyperparameters, the candidate bank, or any archived result.
"""
import sys
import unittest
from pathlib import Path

import numpy as np

CODE = Path(__file__).resolve().parents[1]
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

from msa_dti.config import CANDIDATE_BANK, feasible_candidates  # noqa: E402
from msa_dti.selection import (  # noqa: E402
    InsufficientHistoryError,
    InvalidSelectionInputError,
    NoFeasibleCandidateError,
    calibrated_scores,
    center_scale,
    guarded_replacement,
    history_reference_scale,
    select_candidate,
)

M = len(CANDIDATE_BANK)


def synthetic(seed=7, n_hist=5, m=M):
    rng = np.random.default_rng(seed)
    target_feat = rng.normal(size=(m, 17))
    target_lin = rng.uniform(0.01, 1.0, size=m)
    target_block = rng.normal(size=(m, 8))
    hist_feat = rng.normal(size=(n_hist, m, 17))
    hist_lin = rng.uniform(0.01, 1.0, size=(n_hist, m))
    hist_true = rng.uniform(0.01, 1.0, size=(n_hist, m))
    hist_ref = rng.uniform(0.01, 1.0, size=(n_hist, m))
    hist_block = rng.normal(size=(n_hist, m, 8))
    order = list(range(m))
    return dict(
        target_feat17=target_feat,
        target_lin_losses=target_lin,
        target_block_features=target_block,
        hist_feat17=hist_feat,
        hist_lin_losses=hist_lin,
        hist_true_losses=hist_true,
        hist_ref_scores=hist_ref,
        hist_block_features=hist_block,
        feasible_order=order,
    )


def run(data, **overrides):
    kwargs = dict(k=3, alpha=0.5)
    kwargs.update(overrides)
    return select_candidate(**{**data, **kwargs})


class SelectionBoundaryTests(unittest.TestCase):
    def test_empty_feasible_set_terminates(self):
        data = synthetic()
        with self.assertRaises(NoFeasibleCandidateError):
            center_scale(data["target_lin_losses"], [])
        with self.assertRaises(NoFeasibleCandidateError):
            select_candidate(**{**data, "feasible_order": []}, k=3, alpha=0.5)
        with self.assertRaises(NoFeasibleCandidateError):
            history_reference_scale(data["hist_true_losses"], data["hist_ref_scores"], [])
        data["target_lin_losses"][0] = np.inf
        with self.assertRaises(InvalidSelectionInputError):
            center_scale(data["target_lin_losses"], [0, 1])

    def test_single_feasible_candidate_is_returned(self):
        data = synthetic()
        res = run(data, feasible_order=[3])
        self.assertEqual(res["selected_idx"], 3)
        self.assertEqual(res["reachable_idx"], [3])
        self.assertEqual(res["direct_margin"], 0.0)
        np.testing.assert_array_equal(res["margin_matrix"], np.zeros((1, 1)))

    def test_exact_dual_limit_is_feasible_and_one_below_is_not(self):
        profiles = {
            "1": {
                "0": {"operations": 100, "parameters": 10},
                "6": {"operations": 101, "parameters": 10},
            }
        }
        got = feasible_candidates(profiles, 1, 100.0, 10, bank=(0, 6))
        self.assertEqual(got, [0])
        got = feasible_candidates(profiles, 1, 101.0, 10, bank=(0, 6))
        self.assertEqual(got, [0, 1])

    def test_k_larger_than_donor_pool_matches_k_equal_pool(self):
        data = synthetic(n_hist=4)
        a = run(data, k=999)
        b = run(data, k=4)
        np.testing.assert_array_equal(a["calibrated_scores"], b["calibrated_scores"])
        self.assertEqual(a["selected_idx"], b["selected_idx"])
        self.assertEqual(a["consensus_idx"], b["consensus_idx"])
        self.assertAlmostEqual(a["direct_margin"], b["direct_margin"], places=15)
        self.assertEqual(len(a["reachable_idx"]), 1)
        self.assertEqual(a["reachable_idx"], [a["initial_idx"]])

    def test_one_or_zero_historical_centers_are_rejected(self):
        data = synthetic(n_hist=1)
        with self.assertRaises(InsufficientHistoryError):
            run(data)
        data["hist_feat17"] = data["hist_feat17"][:0]
        data["hist_lin_losses"] = data["hist_lin_losses"][:0]
        data["hist_true_losses"] = data["hist_true_losses"][:0]
        data["hist_ref_scores"] = data["hist_ref_scores"][:0]
        data["hist_block_features"] = data["hist_block_features"][:0]
        with self.assertRaises(InsufficientHistoryError):
            calibrated_scores(
                data["target_feat17"], data["target_lin_losses"],
                data["hist_feat17"], data["hist_lin_losses"],
                data["hist_true_losses"], data["hist_ref_scores"],
                data["feasible_order"], k=1, alpha=0.5,
            )

    def test_nonfinite_and_shape_and_setting_validation(self):
        data = synthetic()
        bad = dict(data)
        bad["target_feat17"] = data["target_feat17"].copy()
        bad["target_feat17"][0, 0] = np.nan
        with self.assertRaises(InvalidSelectionInputError):
            run(bad)
        bad = dict(data)
        bad["hist_feat17"] = data["hist_feat17"][:, :-1, :]
        with self.assertRaises(InvalidSelectionInputError):
            run(bad)
        with self.assertRaises(InvalidSelectionInputError):
            run(data, alpha=1.5)
        with self.assertRaises(InvalidSelectionInputError):
            run(data, k=0)
        with self.assertRaises(InvalidSelectionInputError):
            run(data, feasible_order=[0, 0, 1])
        with self.assertRaises(InvalidSelectionInputError):
            run(data, feasible_order=[0, M + 1])

    def test_guarded_switch_requires_strictly_positive_margin(self):
        self.assertEqual(guarded_replacement(1, 2, 0.0), 1)
        self.assertEqual(guarded_replacement(1, 2, -1e-12), 1)
        self.assertEqual(guarded_replacement(1, 2, 1e-12), 2)
        self.assertEqual(guarded_replacement(1, 1, 1.0), 1)

    def test_tie_break_is_deterministic_and_margin_is_zero(self):
        data = synthetic()
        data["target_feat17"][:] = 0.0
        data["hist_feat17"][:] = 0.0
        data["target_lin_losses"][:] = 1.0
        data["hist_lin_losses"][:] = 1.0
        data["hist_true_losses"][:] = 1.0
        res = run(data, k=1, alpha=0.0, feasible_order=[0, 1, 2])
        self.assertEqual(res["selected_idx"], res["reachable_idx"][0])
        self.assertEqual(res["direct_margin"], 0.0)

    def test_margin_matrix_is_antisymmetric_with_zero_diagonal(self):
        res = run(synthetic(seed=11), k=2, alpha=0.3)
        matrix = np.asarray(res["margin_matrix"])
        np.testing.assert_array_equal(np.diag(matrix), 0.0)
        np.testing.assert_allclose(matrix, -matrix.T, rtol=0, atol=1e-15)


if __name__ == "__main__":
    unittest.main(verbosity=2)