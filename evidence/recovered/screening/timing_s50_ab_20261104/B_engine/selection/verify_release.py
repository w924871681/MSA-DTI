"""Check every packaged file, regenerate the B counts and compare every output."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from uuid import uuid4

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from screen import aggregate


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a-root", type=Path, default=root / "dependencies/stage_a")
    parser.add_argument("--work-dir", type=Path, default=root.parent)
    args = parser.parse_args()
    entries = json.loads((root / "release_manifest.json").read_bytes())["files"]
    for name, expected in entries.items():
        if name.startswith("dependencies/stage_a/"):
            base = args.a_root.resolve()
            path = (base / name.removeprefix("dependencies/stage_a/")).resolve()
        else:
            base = root
            path = (root / name).resolve()
        if not path.is_relative_to(base) or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Invalid archive member: {name}")
    scratch = args.work_dir.resolve() / f"b_replay_{uuid4().hex}"
    scratch.mkdir()
    outputs = ["architecture_counts.csv", "case_winners.csv", "task_scores.csv", "retained_bank.json"]
    try:
        result = aggregate(root, args.a_root, root / "results", scratch)
        for name in outputs:
            if (scratch / name).read_bytes() != (root / "outputs" / name).read_bytes():
                raise ValueError(f"B result does not reproduce: {name}")
    finally:
        for name in outputs:
            (scratch / name).unlink(missing_ok=True)
        scratch.rmdir()
    print(f"PASS: {len(entries)} files, {result['tasks']} tasks, "
          f"{result['retained_including_comparator_count']} retained configurations.")


if __name__ == "__main__":
    main()
