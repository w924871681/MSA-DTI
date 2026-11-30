"""Split frozen Azure series into per-task prefix and future-tail carriers.

The decision phase reads only `*_prefix.bin`; the scoring phase reads the prefix and
the tail and verifies the frozen `prefix_hash`/`future_hash`.  This is file-level
separation inside the package, not an OS permission boundary.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from inputs import AZURE_SPLIT, CODE, DTYPE, cases, digest, read


def series(slug: str) -> tuple[np.ndarray, np.ndarray]:
    path = CODE / "data" / "azure_series" / f"{slug.split('_')[0]}.npz"
    with np.load(path, allow_pickle=False) as z:
        return z["timestamp"].copy(), z["raw"].copy()


def build() -> dict:
    AZURE_SPLIT.mkdir(parents=True, exist_ok=True)
    tasks = {}
    cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for c in cases("azure"):
        slug = c["slug"]
        if slug in cache:
            ts, raw = cache[slug]
        else:
            ts, raw = series(slug)
            cache[slug] = (ts, raw)
        end = int(c["T"]) + int(c["B"]) + int(c["H"])
        if end > len(ts):
            raise ValueError(f"Azure task {slug} exceeds series length")
        prefix = np.empty(int(c["T"]) + 1, dtype=DTYPE)
        prefix["timestamp"], prefix["raw"] = ts[: int(c["T"]) + 1], raw[: int(c["T"]) + 1]
        tail = np.empty(end - int(c["T"]) - 1, dtype=DTYPE)
        tail["timestamp"], tail["raw"] = ts[int(c["T"]) + 1 : end], raw[int(c["T"]) + 1 : end]
        prefix_bytes, tail_bytes = prefix.tobytes(), tail.tobytes()
        full = prefix_bytes + tail_bytes
        if digest(prefix_bytes) != c["prefix_hash"] or digest(full) != c["future_hash"]:
            raise ValueError(f"Frozen Azure carrier mismatch for {slug}")
        prefix_name, tail_name = f"{slug}_prefix.bin", f"{slug}_tail.bin"
        (AZURE_SPLIT / prefix_name).write_bytes(prefix_bytes)
        (AZURE_SPLIT / tail_name).write_bytes(tail_bytes)
        tasks[slug] = dict(
            prefix=prefix_name,
            tail=tail_name,
            prefix_bytes=len(prefix_bytes),
            tail_bytes=len(tail_bytes),
            future_bytes=len(full),
            prefix_sha256=digest(prefix_bytes),
            tail_sha256=digest(tail_bytes),
            future_sha256=digest(full),
        )
    manifest = dict(
        scope="Per-task Azure file-level split; prefix is readable during decide, tail is read only after the decision seal.",
        source="code/data/azure_series/*.npz (frozen package data)",
        tasks=tasks,
    )
    (AZURE_SPLIT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def check() -> dict:
    manifest = read(AZURE_SPLIT / "manifest.json")
    selected = cases("azure")
    if len(manifest["tasks"]) != len(selected):
        raise ValueError("Azure split manifest task count differs from protocol")
    for c in selected:
        entry = manifest["tasks"][c["slug"]]
        prefix = (AZURE_SPLIT / entry["prefix"]).read_bytes()
        tail = (AZURE_SPLIT / entry["tail"]).read_bytes()
        if len(prefix) != entry["prefix_bytes"] or digest(prefix) != c["prefix_hash"]:
            raise ValueError(f"Azure split prefix mismatch: {c['slug']}")
        if len(prefix) + len(tail) != entry["future_bytes"] or digest(prefix + tail) != c["future_hash"]:
            raise ValueError(f"Azure split future mismatch: {c['slug']}")
    return dict(status="PASS", tasks=len(selected), manifest_sha256=digest((AZURE_SPLIT / "manifest.json").read_bytes()))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    result = check() if args.check else build()
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())