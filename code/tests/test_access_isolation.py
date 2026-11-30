"""Access-isolation and checkpoint-identity tests (C05/C02)."""
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

CODE = Path(__file__).resolve().parents[1]
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

import inputs  # noqa: E402
import run_targets  # noqa: E402
from msa_dti.config import CANDIDATE_BANK  # noqa: E402


class FutureAccessTests(unittest.TestCase):
    def test_future_carrier_is_blocked_by_default(self):
        with self.assertRaises(inputs.FutureAccessDenied):
            inputs.carrier("E", {"slug": "unit_test"}, None, prefix=False)

    def test_future_truth_is_blocked_by_default(self):
        with self.assertRaises(inputs.FutureAccessDenied):
            inputs.truth({"slug": "unit_test"}, b"", )

    def test_tampered_future_payload_fails_hash_check(self):
        rows = np.zeros(3, dtype=inputs.DTYPE)
        rows["timestamp"] = [0, 1, 2]
        rows["raw"][:, 3] = [1.0, 2.0, 3.0]
        raw = rows.tobytes()
        case = dict(slug="unit", T=0, B=1, H=1, future_hash=inputs.digest(raw))
        y, valid = inputs.truth(case, raw, allow_future=True)
        self.assertTrue(valid.all())
        self.assertEqual(y.shape, (1, 1))
        bad = bytearray(raw)
        bad[0] ^= 0xFF
        with self.assertRaises(ValueError):
            inputs.truth(case, bytes(bad), allow_future=True)

    def test_frozen_manifest_detects_mismatch(self):
        self.assertTrue(run_targets.verify_frozen_manifest())
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            lines = []
            for i, rel in enumerate(run_targets.FROZEN_CACHE_FILES):
                path = root / rel
                path.parent.mkdir(parents=True, exist_ok=True)
                payload = f"frozen-{i}".encode()
                path.write_bytes(payload)
                digest = hashlib.sha256(payload).hexdigest()
                if i == 0:
                    digest = "0" * 64
                lines.append(f"{digest}  {rel}")
            (root / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")
            with self.assertRaises(RuntimeError):
                run_targets.verify_frozen_manifest(root)


class CheckpointIdentityTests(unittest.TestCase):
    def _write(self, folder: Path, tensors: dict) -> tuple[Path, str]:
        path = folder / "strong_H1_A0.pt"
        torch.save({"state_dict": tensors}, path)
        return path, run_targets.file_sha256(path)

    def test_hash_and_parameter_identity_are_enforced(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            path, digest = self._write(folder, {"w": torch.zeros(3), "b": torch.ones(2)})
            profiles = {"1": {"0": {"sha256": digest, "parameters": 5}}}
            state, chosen, got = run_targets.load_source_state_verified(folder, 1, 0, profiles)
            self.assertEqual(chosen, path)
            self.assertEqual(got, digest)
            self.assertEqual(int(sum(t.numel() for t in state.values())), 5)
            with self.assertRaises(ValueError):
                run_targets.load_source_state_verified(
                    folder, 1, 0, {"1": {"0": {"sha256": "f" * 64, "parameters": 5}}}
                )
            with self.assertRaises(ValueError):
                run_targets.load_source_state_verified(
                    folder, 1, 0, {"1": {"0": {"sha256": digest, "parameters": 6}}}
                )

    def test_tensor_state_hash_changes_with_weights(self):
        state = {"a": torch.arange(4.0), "b": torch.zeros(2)}
        before = run_targets.tensor_state_sha(state)
        state["a"][0] = 1.0
        self.assertNotEqual(before, run_targets.tensor_state_sha(state))


class EmptyFeasibleDecisionTests(unittest.TestCase):
    def test_no_feasible_budget_is_sealed_without_adaptation(self):
        too_large = {"operations": 1e18, "parameters": 1e18}
        profiles = {
            H: {str(arch): dict(too_large) for arch in CANDIDATE_BANK}
            for H in ("1", "4")
        }
        case = dict(slug="unit", VM="vm-unit", H=1, K=10, seed=2904)
        with tempfile.TemporaryDirectory() as tmp:
            sealed = run_targets.decide_task(
                "E", case, {}, ["tight", "medium"], torch.device("cpu"),
                Path(tmp) / "weights", profiles, Path(tmp) / "seal",
            )
        self.assertEqual(len(sealed), 2)
        for item in sealed:
            self.assertEqual(item["status"], "terminated_no_feasible_candidate")
            self.assertEqual(item["feasible"], [])


class AzureSplitTests(unittest.TestCase):
    def test_azure_split_prefix_and_future_identity(self):
        case = inputs.cases("azure")[0]
        prefix = inputs.carrier("azure", case, None, prefix=True)
        future = inputs.carrier("azure", case, None, prefix=False, allow_future=True)
        self.assertEqual(inputs.digest(prefix), case["prefix_hash"])
        self.assertEqual(inputs.digest(future), case["future_hash"])
        self.assertLess(len(prefix), len(future))
        # The prefix file is physically shorter than the future carrier; no future
        # tail is returned by a prefix request.
        self.assertTrue(future.startswith(prefix))

    def test_terminated_budgets_do_not_open_future(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "access.jsonl"
            rows = run_targets.score_task(
                "E", {"slug": "unit"}, [{"status": "terminated_no_feasible_candidate"}],
                torch.device("cpu"), None, log,
            )
            self.assertEqual(rows, [])
            self.assertFalse(log.exists())


class TerminationFlowTests(unittest.TestCase):
    def test_main_marks_future_skipped_for_terminated_budgets(self):
        import contextlib
        import io
        from unittest import mock

        fake = dict(slug="unit_terminated", VM="vm-unit", H=1, K=10, seed=2904,
                    prefix_hash="", T=0, B=1)
        huge = {str(h): {str(a): {"operations": 1e18, "parameters": 1e18} for a in CANDIDATE_BANK}
                for h in (1, 4)}
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            output = tmp / "external-output"
            (tmp / "prefix.bin").write_bytes(b"prefix")
            with mock.patch.object(run_targets, "cases", return_value=[fake]),                  mock.patch.object(run_targets, "load_resource_profiles", return_value=huge),                  mock.patch.object(run_targets, "prepare_prefix",
                                   return_value=(tmp / "prefix.bin", {})),                  mock.patch.object(run_targets, "WORK", tmp / "fresh-work"),                  mock.patch.object(sys, "argv", [
                     "run_targets.py", "--dataset", "azure", "--tasks", "1",
                     "--budgets", "tight", "--device", "cpu",
                     "--weights-dir", str(tmp / "weights"),
                     "--allow-azure-logical-fallback",
                     "--output-dir", str(output),
                 ]):
                with contextlib.redirect_stdout(io.StringIO()):
                    rc = run_targets.main()
            self.assertEqual(rc, 0)
            events = [json.loads(line)["event"] for line in (output / "access_log.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertIn("future_skipped", events)
            self.assertNotIn("future_open", events)
            decision = json.loads((output / "sealed" / "azure" / fake["slug"] / "decision.json").read_text(encoding="utf-8"))
            self.assertEqual(decision["budgets"][0]["status"], "terminated_no_feasible_candidate")


class SourceModeTests(unittest.TestCase):
    def test_retrained_mode_is_refused_before_any_cache_use(self):
        from unittest import mock
        with mock.patch.object(sys, "argv", [
            "run_targets.py", "--dataset", "azure", "--tasks", "1",
            "--weights-dir", "unused", "--source-mode", "retrained",
        ]):
            with self.assertRaises(SystemExit) as caught:
                run_targets.main()
        self.assertEqual(caught.exception.code, 2)


class ScorePreflightTests(unittest.TestCase):
    def test_tampered_state_blocks_future_open(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "access.jsonl"
            state_path = Path(tmp) / "state.pt"
            state_path.write_bytes(b"not the sealed checkpoint")
            sealed = [{
                "status": "deployed", "budget": "tight",
                "state_path": str(state_path),
                "state_file_sha": "0" * 64,
            }]
            with self.assertRaises(RuntimeError):
                run_targets.score_task("E", {"slug": "case"}, sealed, None, None, log)
            self.assertFalse(log.exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
