"""Read only previously sealed C1 adaptation and validation records for the old Cal20.

The two worker receipts identify the historical optimizer run. No check/future data
or model performance is used to choose a VM, a task, or an architecture for reuse.
The caller supplies the source-checkpoint digest and independently prepared prefix,
validation labels and validation origins. Only exact matches are returned.
"""
import hashlib
import io
import json
from pathlib import Path

import numpy as np


WORKER_RECEIPTS = (
    "3fc9dde5e86f9ebee4d570c63341b216f1f4eca80a699f5f5e28d49d771c3a4e",
    "617e7f5712f1770fb8feac344e148bb6539bd5779dcc9379c3d49def3826625d",
)
SOURCE_DIGESTS = {
    "src/msa_dti/diagnostics.py": "01b72a0d5bb9d369c3455047a69ab724683dc799e4d860c94fd7e1bcc256ea30",
    "src/msa_dti/features.py": "9a1131dca1dea3154e574a4ace955324e3281767644143333cd6ed2bd631c24f",
    "src/msa_dti/prefix.py": "d47c184af406ba70228a4e7023c6b6c3a2ee322b8e865a61fd379bfc594af551",
    "data/bitbrains/data/source_normalization.json": "552ec54c8cf3e7fc79974fe29a6339f4ba12a5ee182a924c4d8a7220e9f56023",
}


def checked_bytes(path, expected):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Historical archive digest mismatch: {path}")
    return data


class MatchedCache:
    def __init__(self, experiment_root):
        self.root = Path(experiment_root).resolve()
        for name, digest in SOURCE_DIGESTS.items():
            checked_bytes(self.root / name, digest)
        self.case_receipts = {}
        for index, digest in enumerate(WORKER_RECEIPTS):
            path = self.root / f"results/receipts/diagnostic_adapt_matched_calibration_{index}.json"
            worker = json.loads(checked_bytes(path, digest))
            if worker["status"] != "PASS":
                raise ValueError(f"Unverified historical worker: {path}")
            for key, value in worker["outputs"].items():
                canonical = Path(key.replace("\\", "/"))
                slug = canonical.parent.name
                expected = Path("results/diagnostics/matched") / slug / "adaptation.json"
                if canonical != expected or slug in self.case_receipts:
                    raise ValueError(f"Invalid archived receipt: {key}")
                self.case_receipts[slug] = value
        if len(self.case_receipts) != 80:
            raise ValueError("The historical two-worker calibration manifest is incomplete")
        self._cases = {}

    def _case(self, slug):
        if slug not in self._cases:
            folder = self.root / "results/diagnostics/matched" / slug
            receipt = json.loads(checked_bytes(folder / "adaptation.json", self.case_receipts[slug]))
            files = receipt["files"]
            if receipt["status"] != "PASS" or receipt["access"]["denied"]:
                raise ValueError(f"Unverified historical adaptation: {slug}")
            result = json.loads(checked_bytes(folder / "candidates.json", files["candidates.json"]))
            case = result["case"]
            if (case["slug"] != slug or case["role"] != "calibration" or
                    result.get("future_access") is not False):
                raise ValueError(f"Unexpected historical role or future access at {slug}")
            rows = {r["token"]: r for r in result["rows"]}
            if len(rows) != len(result["rows"]):
                raise ValueError(f"Repeated historical candidate at {slug}")
            prefix = self.root / "data/prefix" / slug / "prefix.bin"
            self._cases[slug] = (folder, files, case, rows, hashlib.sha256(prefix.read_bytes()).hexdigest())
        return self._cases[slug]

    def lookup(self, case, arch_id, source_sha, prefix_sha, expected_labels, origins):
        """Return the exact sealed adapted state and validation predictions, or None for a cache miss."""
        slug = case["slug"]
        if slug not in self.case_receipts or not 0 <= arch_id < 66:
            return None
        folder, files, old, rows, old_prefix_sha = self._case(slug)
        if prefix_sha != old_prefix_sha:
            return None
        if any(old[key] != case[key] for key in ("VM", "H", "K", "seed", "T")):
            return None
        name = f"C1_A{arch_id}"
        row = rows.get(name)
        if row is None or row["source_sha256"] != source_sha or row["steps"] != 50:
            return None
        if row["arch_index"] != arch_id or row["state_file"] != f"{name}.pt":
            raise ValueError(f"Invalid archived architecture mapping: {slug}/{name}")
        path = folder / row["state_file"]
        if row["state_sha256"] != files[path.name]:
            raise ValueError(f"Conflicting archived state digest: {path}")
        checked_bytes(path, files[path.name])
        val_name = f"{name}.validation.npz"
        payload = checked_bytes(folder / val_name, files[val_name])
        with np.load(io.BytesIO(payload), allow_pickle=False) as data:
            pred = data["predictions"]
            target = data["targets"]
            if not np.array_equal(target, expected_labels) or not np.array_equal(data["origins"], origins):
                return None
            if pred.shape != target.shape or pred.ndim != 2 or len(pred) == 0:
                raise ValueError(f"Invalid archived prediction shape: {slug}/{name}")
            losses = np.square(pred.astype(np.float64) - target.astype(np.float64)).mean(axis=1)
            mse = float(losses.mean())
            if (not np.isfinite(mse) or mse < 0 or not np.array_equal(losses, data["losses"]) or
                    mse != row["validation_mean"]):
                raise ValueError(f"Invalid archived validation record: {slug}/{name}")
        return {
            "predictions": pred, "validation_mse": mse,
            "state_tensor_sha256": row["tensor_sha256"], "state_sha256": files[path.name],
            "state_path": path, "validation_npz_sha256": files[val_name],
            "candidate_manifest_sha256": files["candidates.json"],
        }
