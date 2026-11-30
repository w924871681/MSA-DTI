"""Check archived files and reproduce the three ranking outputs in memory."""
import hashlib
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from select_reference import calculate


def main():
    root = Path(__file__).resolve().parents[1]
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    for name, expected in manifest["files"].items():
        path = (root / name).resolve()
        if not path.is_relative_to(root):
            raise ValueError(f"Invalid manifest path: {name}")
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Missing or altered input: {name}")
    result, files = calculate(root / "protocol.json", root / "inputs/validation_mse.csv")
    for name, content in files.items():
        if content != (root / "outputs" / name).read_bytes():
            raise ValueError(f"Replay differs: {name}")
    print(f"PASS: {len(manifest['files'])} files verified, {result['scores']} scores replayed, "
          f"selected {result['source_initialization_token']}.")


if __name__ == "__main__":
    main()
