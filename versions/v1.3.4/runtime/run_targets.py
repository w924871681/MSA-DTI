from pathlib import Path
import torch, numpy as np, hashlib, json
from msa_dti_native.prefix import prefix_selection
from msa_dti_v13.adaptation import early_stop_base02,adapt_model_spa
from msa_dti_v13.config import load_resource_profiles
DATA_DIR=Path(__file__).resolve().parent/'data'
def read(p): return json.loads(p.read_bytes())
def digest(b):return hashlib.sha256(b).hexdigest()
def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()

def tensor_state_sha(state: dict[str, torch.Tensor]) -> str:
    h = hashlib.sha256()
    for name in sorted(state):
        tensor = state[name].detach().cpu()
        h.update(name.encode())
        h.update(str(tuple(tensor.shape)).encode())
        h.update(str(tensor.dtype).encode())
        h.update(np.ascontiguousarray(tensor.numpy()).tobytes())
    return h.hexdigest()

def _checkpoint_candidates(weights_dir: Path, horizon: int, arch_id: int) -> list[Path]:
    return [
        weights_dir / f"H{horizon}_A{arch_id}.pt",
        weights_dir / "msa" / f"strong_H{horizon}_A{arch_id}.pt",
        weights_dir / f"strong_H{horizon}_A{arch_id}.pt",
        weights_dir / f"H{horizon}" / f"A{arch_id}.pt",
        weights_dir / "checkpoints" / f"H{horizon}" / f"A{arch_id}.pt",
    ]

def load_source_state_verified(
    weights_dir: Path,
    horizon: int,
    arch_id: int,
    profiles: dict | None = None,
) -> tuple[dict[str, torch.Tensor], Path, str]:
    """Load one source checkpoint and verify its file digest against the frozen profile.

    The resource profile records ``sha256`` and ``parameters`` for every
    horizon/architecture pair.  A checkpoint is accepted only when its file hash
    matches the profile and the state dictionary contains exactly the recorded
    number of parameters.
    """
    if profiles is None:
        profiles = load_resource_profiles(DATA_DIR / "budget_resource_profiles.json")
    entry = profiles[str(horizon)][str(arch_id)]
    expected_sha = str(entry["sha256"])
    expected_params = int(entry["parameters"])
    chosen = next((p for p in _checkpoint_candidates(Path(weights_dir), horizon, arch_id) if p.is_file()), None)
    if chosen is None:
        raise FileNotFoundError(
            f"Source checkpoint for H={horizon}, A{arch_id} not found under {weights_dir}"
        )
    got_sha = file_sha256(chosen)
    if got_sha != expected_sha:
        raise ValueError(
            f"Source checkpoint identity mismatch for H={horizon}, A{arch_id}: "
            f"{chosen} has SHA-256 {got_sha}, frozen profile expects {expected_sha}"
        )
    obj = torch.load(chosen, map_location="cpu", weights_only=True)
    state = obj["state_dict"] if isinstance(obj, dict) and "state_dict" in obj else obj
    if not isinstance(state, dict) or not state:
        raise ValueError(f"Checkpoint {chosen} does not contain a state dictionary")
    numel = int(sum(int(t.numel()) for t in state.values()))
    if numel != expected_params:
        raise ValueError(
            f"Checkpoint {chosen} has {numel} parameters, frozen profile expects {expected_params}"
        )
    if not all(torch.isfinite(t).all() for t in state.values() if torch.is_floating_point(t)):
        raise ValueError(f"Checkpoint {chosen} contains non-finite weights")
    return state, chosen, got_sha
