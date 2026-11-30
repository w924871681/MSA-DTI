"""Read frozen task identities and reconstruct the exact input carriers from the provider data."""
import hashlib
import io
import json
import zipfile
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

CODE = Path(__file__).resolve().parent
WORK = CODE.parent / "work"
AZURE_SPLIT = CODE / "data" / "azure_series_split"
DTYPE = np.dtype([("timestamp", "<i8"), ("raw", "<f8", (10,))])
TIERS = ("tight", "medium", "loose")
METHODS = {"msa":"MSA-DTI", "pt":"PT-FT", "medet":"MeDeT-style", "scratch":"Scratch50",
           "meta_nas_lite":"Meta+NAS-lite", "zero_nas":"Zero-shot NAS",
           "zero_nas_ft":"Zero-shot NAS+FT", "h_meta_nas":"H-Meta-NAS-based"}

def read(path):
    return json.loads(path.read_bytes())

def digest(data):
    return hashlib.sha256(data).hexdigest()

def file_hash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def cases(stage):
    data = read(CODE/"protocol"/stage/("tasks.json" if stage=="A" else "cases.json"))
    return data["cases"] if stage=="B" else data

@lru_cache(maxsize=2)
def provider(path):
    expected = read(CODE/"native/protocol/source_development.json")["archive_sha256"]
    if file_hash(path) != expected:
        raise ValueError(f"fastStorage.zip SHA-256 must be {expected}")
    return zipfile.ZipFile(path)

@lru_cache(maxsize=4)
def bit_rows(path, name, parser):
    data = provider(path).read(name)
    if parser == "pandas":
        a = pd.read_csv(io.BytesIO(data), sep=";").to_numpy(np.float64)
    else:
        def number(field):
            try:
                return float(field)
            except ValueError:
                return float("nan")
        a = np.array([[number(s) for s in line.split(b";")] for line in data.splitlines()[1:] if line.strip()])
    rows = np.empty(len(a), dtype=DTYPE)
    rows["timestamp"], rows["raw"] = a[:,0], a[:,1:]
    return rows

class FutureAccessDenied(RuntimeError):
    """Raised when future evaluation data are read outside the scoring phase."""


@lru_cache(maxsize=8)
def bit_prefix_rows(path, name, parser, native_start, count):
    """Read only the prefix rows from the archive member (never the future tail)."""
    with provider(path).open(name) as stream:
        header = stream.readline()
        kept = []
        seen = 0
        for line in stream:
            if not line.strip():
                continue
            if seen >= native_start:
                kept.append(line)
            seen += 1
            if len(kept) >= count:
                break
        if len(kept) < count:
            raise ValueError(f"Prefix shorter than {count} rows in {name}")
    if parser == "pandas":
        a = pd.read_csv(io.BytesIO(header + b"".join(kept)), sep=";").to_numpy(np.float64)
    else:
        def number(field):
            try:
                return float(field)
            except ValueError:
                return float("nan")
        a = np.array([[number(s) for s in line.split(b";")] for line in b"".join(kept).splitlines() if line.strip()])
    rows = np.empty(len(a), dtype=DTYPE)
    rows["timestamp"], rows["raw"] = a[:,0], a[:,1:]
    return rows


def _azure_split(c, prefix):
    """Read the pre-split Azure carrier when present.

    The decision phase can open only the prefix file.  The scoring phase reads the
    prefix and the future tail and reconstructs the same full carrier as the frozen
    workbook.  This is file-level separation inside one package, not OS-level
    access control.
    """
    slug = c["slug"]
    manifest_path = AZURE_SPLIT / "manifest.json"
    if not manifest_path.is_file():
        return None
    manifest = read(manifest_path)
    entry = manifest.get("tasks", {}).get(slug)
    if entry is None:
        raise ValueError(f"Azure split manifest has no task {slug}")
    prefix_path = AZURE_SPLIT / entry["prefix"]
    tail_path = AZURE_SPLIT / entry["tail"]
    prefix_bytes = prefix_path.read_bytes()
    if (len(prefix_bytes) != entry["prefix_bytes"]
            or digest(prefix_bytes) != entry["prefix_sha256"]
            or digest(prefix_bytes) != c["prefix_hash"]):
        raise ValueError(f"Azure prefix identity mismatch: {slug}")
    if prefix:
        return prefix_bytes
    tail_bytes = tail_path.read_bytes()
    if digest(tail_bytes) != entry["tail_sha256"]:
        raise ValueError(f"Azure split file hash mismatch: {tail_path}")
    future_bytes = prefix_bytes + tail_bytes
    if len(future_bytes) != entry["future_bytes"] or digest(future_bytes) != c["future_hash"]:
        raise ValueError(f"Azure future identity mismatch: {slug}")
    return future_bytes


def require_azure_split(cohort):
    """Fail closed before execution without reading any future bytes."""
    path = AZURE_SPLIT / "manifest.json"
    if not path.is_file():
        raise ValueError("Strict frozen Azure execution requires azure_series_split/manifest.json")
    manifest = read(path)
    for case in cohort:
        entry = manifest.get("tasks", {}).get(case["slug"])
        if entry is None:
            raise ValueError(f"Azure split manifest has no task {case['slug']}")
        for key in ("prefix", "tail"):
            payload = (AZURE_SPLIT / entry[key]).resolve()
            if not payload.is_relative_to(AZURE_SPLIT.resolve()) or not payload.is_file():
                raise ValueError(f"Azure split {key} file missing or outside split directory")


def carrier(stage, c, raw_path, *, prefix=False, allow_future=False):
    if not prefix and not allow_future:
        raise FutureAccessDenied(
            f"Future carrier access for {c['slug']} is restricted to the scoring phase; "
            "pass allow_future=True only after the decision record has been sealed."
        )
    if stage == "azure":
        split = _azure_split(c, prefix)
        if split is not None:
            return split
        slug = c["slug"].split("_")[0]
        with np.load(CODE/"data/azure_series"/(slug+".npz"), allow_pickle=False) as d:
            rows = np.empty(len(d["timestamp"]), dtype=DTYPE)
            rows["timestamp"], rows["raw"] = d["timestamp"], d["raw"]
        end = c["T"]+1 if prefix else c["T"]+c["B"]+c["H"]
        return rows[:end].tobytes()
    name = c.get("raw_member", f"fastStorage/2013-8/{c['VM'].split(':')[-1]}.csv")
    if prefix:
        rows = bit_prefix_rows(raw_path, name, "pandas" if stage=="A" else "float",
                               c["native_start"], c["T"] + 1)
        return rows.tobytes()
    rows = bit_rows(raw_path, name, "pandas" if stage=="A" else "float")[c["native_start"]:]
    end = c["T"] + c["B"] + c["H"]
    return rows[:end].tobytes()

def materialize(stage, raw_path, destination):
    for c in cases(stage):
        slug = c["slug"]+".bin"
        pre = carrier(stage,c,raw_path,prefix=True)
        if stage=="A":
            expected = read(CODE/"protocol/A/sha256.json")["prefixes/"+slug]
        else:
            expected = c.get("prefix_hash",c.get("prefix_sha256"))
        parts = [("prefixes" if stage in ("A","B") else "prefix", pre, expected)]
        if stage!="A":
            full = carrier(stage,c,raw_path,allow_future=True)
            if stage in ("C","D"):
                parts.append(("assessment",full[len(pre):],c["post_sha256"]))
            elif stage=="B":
                parts.append(("check",full,c["check_sha256"]))
            else:
                parts.append(("future",full,c["future_hash"]))
        for folder, payload, expected in parts:
            if digest(payload)!=expected:
                raise ValueError(f"Input fingerprint mismatch: {stage}/{folder}/{slug}")
            out=destination/folder/slug
            out.parent.mkdir(parents=True,exist_ok=True)
            out.write_bytes(payload)

def truth(c, raw, *, allow_future=False):
    if not allow_future:
        raise FutureAccessDenied(
            f"Future truth access for {c['slug']} is restricted to the scoring phase."
        )
    if digest(raw)!=c["future_hash"]:
        raise ValueError("Incorrect scoring carrier for "+c["slug"])
    rows=np.frombuffer(raw,dtype=DTYPE)
    origins=np.arange(c["T"],c["T"]+c["B"])
    y=rows["raw"][origins[:,None]+np.arange(1,c["H"]+1),3]
    valid=np.all(np.isfinite(y)&(y>=0),axis=1)
    return (y[valid]/100).astype(np.float32),valid

def metrics(prediction, y):
    if prediction.shape!=y.shape or not np.isfinite(prediction).all():
        raise ValueError("Prediction shape or finite-value check failed")
    delta=prediction.astype(np.float64)-y.astype(np.float64)
    losses=np.square(delta).mean(1)
    worst=max(1,round(.10*len(losses)))
    return dict(MSE=losses.mean(),MAE=np.abs(delta).mean(),Worst10=np.sort(losses)[-worst:].mean())

