"""R119 Step 1: Stream-extract UFCG (27 sealed projects) and Rnd (6 sealed VMs) into prefix & future binary carriers.

Strictly separates prefix carriers (<= cutoff) from future carriers (blocked during prefix phase).
Verifies publisher archive metadata, ZIP member CRC32, and records exact objective coverage.
"""
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import struct
import sys
import time
import zipfile
import zlib

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
BASE = ROOT.parent
R01 = BASE / "r01_20261115_0412"
R58 = BASE / "r58_adapt_20261120"
R78 = BASE / "r78_external_provenance_20261122"
R99 = BASE / "r99_matched_service_strict_transfer_20261123"

sys.path.insert(0, str(R99 / "src"))
sys.path.insert(0, str(R58 / "src"))
import cpu_carrier99 as cc99
import states58 as s58

API = "https://data.mendeley.com/public-api/datasets/trvb5k4x5m/files?version=2&folder_id=root"
ARCHIVE_SIZE = 576563213
ARCHIVE_SHA = "4994783a5e0cfa204273083060b4895ae4ba50ba1d24e99920fd0f68bc2cd976"
TARGET_MEMBER = "Dataset on Resource Allocation and Usage for a Private Cloud/servers_utilization.csv"


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha_file(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def get_mendeley_url():
    import subprocess
    api_raw = subprocess.check_output(["curl", "-sS", "--max-time", "20", API]).decode("utf8")
    files = json.loads(api_raw)
    for item in files:
        content = item.get("content_details", {})
        if content.get("sha256_hash") == ARCHIVE_SHA and int(content.get("size", 0)) == ARCHIVE_SIZE:
            raw_url = content["download_url"]
            eff = subprocess.check_output(
                ["curl", "-sS", "-I", "-L", "--max-time", "20", "-o", "/dev/null", "-w", "%{url_effective}", raw_url]
            ).decode("utf8").strip()
            print("Resolved direct S3 host:", eff.split("/")[2], flush=True)
            return None, eff
    raise RuntimeError("Could not locate verified Mendeley V2 archive URL")


def fetch_range(sess, url, off, length):
    import subprocess
    end = off + length - 1
    for attempt in range(6):
        try:
            out = subprocess.check_output(
                ["curl", "-sS", "--fail", "--max-time", "60", "-H", f"Range: bytes={off}-{end}", url]
            )
            assert len(out) == length, f"Expected {length}, got {len(out)}"
            return out
        except Exception as ex:
            print(f"  retry range {off}-{end} attempt={attempt} err={ex}", flush=True)
            if attempt == 5:
                raise
            time.sleep(2 * (attempt + 1))


def stream_ufcg_utilization(target_uuids):
    """Parallel HTTP-Range download of servers_utilization.csv (8 threads), verify exact ZIP CRC32 & size, keep only target VMs."""
    from concurrent.futures import ThreadPoolExecutor

    print("Querying Mendeley V2 API...", flush=True)
    sess, url = get_mendeley_url()
    # Read central directory to confirm exact offset, compress_size, file_size, CRC
    end = fetch_range(sess, url, ARCHIVE_SIZE - 22, 22)
    tag, _, _, _, n, nbytes, offset, _ = struct.unpack("<4s4H2LH", end)
    assert tag == b"PK\x05\x06"
    central = fetch_range(sess, url, offset, nbytes)
    copied_end = struct.pack("<4s4H2LH", tag, 0, 0, n, n, nbytes, 0, 0)
    with zipfile.ZipFile(io.BytesIO(central + copied_end)) as zf:
        info = zf.getinfo(TARGET_MEMBER)
    assert info.header_offset > 0 and info.header_offset < offset
    hdr = fetch_range(sess, url, info.header_offset, 30)
    h = struct.unpack("<4s5H3L2H", hdr)
    assert h[0] == b"PK\x03\x04" and h[3] == 8
    fname_len, extra_len = h[-2], h[-1]
    data_start = info.header_offset + 30 + fname_len + extra_len
    data_end = data_start + info.compress_size - 1
    print(f"Downloading {TARGET_MEMBER}: compressed={info.compress_size/1e6:.1f}MB, uncompressed={info.file_size/1e6:.1f}MB", flush=True)

    # Parallel 1MB chunk fetch into /dev/shm temporary compressed file (196MB fits easily in RAM)
    comp_file = OUT / "ufcg_util_deflate.bin"
    chunk_size = 1024 * 1024
    chunks = []
    pos = data_start
    while pos <= data_end:
        clen = min(chunk_size, data_end - pos + 1)
        chunks.append((len(chunks), pos, clen))
        pos += clen
    t0 = time.perf_counter()

    def dl_one(item):
        idx, off, clen = item
        return idx, fetch_range(None, url, off, clen)

    if not (comp_file.exists() and comp_file.stat().st_size == info.compress_size):
        parts = [None] * len(chunks)
        done = 0
        with ThreadPoolExecutor(max_workers=16) as ex:
            for idx, data in ex.map(dl_one, chunks):
                parts[idx] = data
                done += 1
                if done % 20 == 0 or done == len(chunks):
                    print(f"  downloaded {done}/{len(chunks)} chunks ({100.0*done/len(chunks):.1f}%) elapsed={time.perf_counter()-t0:.1f}s", flush=True)
        with comp_file.open("wb") as wf:
            for p in parts:
                wf.write(p)
        del parts
    assert comp_file.stat().st_size == info.compress_size

    print("Decompressing & filtering 27 sealed UFCG VMs...", flush=True)
    decomp = zlib.decompressobj(-15)
    crc = 0
    total_uncomp = 0
    buf = b""
    header = None
    col_id = col_ts = col_cpu = None
    vm_stamps = defaultdict(list)
    vm_vals = defaultdict(list)
    total_rows = 0
    kept_rows = 0
    t1 = time.perf_counter()

    with comp_file.open("rb") as rf:
        while True:
            comp_chunk = rf.read(4 * 1024 * 1024)
            if not comp_chunk:
                break
            raw = decomp.decompress(comp_chunk)
            crc = zlib.crc32(raw, crc)
            total_uncomp += len(raw)
            buf += raw
            lines = buf.split(b"\n")
            buf = lines.pop()
            for line in lines:
                line = line.strip()
                if not line:
                    continue
                if header is None:
                    header = [x.strip().strip('"') for x in line.decode("utf8").split(",")]
                    print("UFCG CSV header:", header, flush=True)
                    col_id = header.index("server_id")
                    col_ts = header.index("timestamp")
                    col_cpu = header.index("vcpu_utilization")
                    continue
                total_rows += 1
                parts = line.decode("utf8").split(",")
                sid = parts[col_id].strip().strip('"')
                if sid in target_uuids:
                    kept_rows += 1
                    ts_raw = parts[col_ts].strip().strip('"')
                    try:
                        ts = int(float(ts_raw))
                    except ValueError:
                        ts = int(datetime.fromisoformat(ts_raw.replace("Z", "+00:00")).timestamp())
                    val_raw = parts[col_cpu].strip().strip('"')
                    try:
                        val = float(val_raw)
                    except ValueError:
                        val = float("nan")
                    vm_stamps[sid].append(ts)
                    vm_vals[sid].append(val)

    tail = decomp.flush()
    if tail:
        crc = zlib.crc32(tail, crc)
        total_uncomp += len(tail)
        buf += tail
    if buf.strip():
        parts = buf.strip().decode("utf8").split(",")
        sid = parts[col_id].strip().strip('"')
        if sid in target_uuids:
            kept_rows += 1
            ts_raw = parts[col_ts].strip().strip('"')
            try:
                ts = int(float(ts_raw))
            except ValueError:
                ts = int(datetime.fromisoformat(ts_raw.replace("Z", "+00:00")).timestamp())
            try:
                val = float(parts[col_cpu].strip().strip('"'))
            except ValueError:
                val = float("nan")
            vm_stamps[sid].append(ts)
            vm_vals[sid].append(val)

    assert total_uncomp == info.file_size, f"Size mismatch: {total_uncomp} vs {info.file_size}"
    assert (crc & 0xffffffff) == info.CRC, f"CRC mismatch: {crc & 0xffffffff} vs {info.CRC}"
    assert kept_rows > 0, "No rows matched sealed VM UUIDs!"
    comp_file.unlink(missing_ok=True)
    print(f"VERIFIED UFCG servers_utilization.csv: size={total_uncomp}, crc={crc & 0xffffffff}, total_rows={total_rows:,}, kept={kept_rows:,} in {time.perf_counter()-t1:.1f}s", flush=True)
    return header, (col_id, col_ts, col_cpu), vm_stamps, vm_vals, int(crc & 0xffffffff)


def prepare_ufcg():
    from msa_dti.prefix import prefix_selection
    from msa_dti.features import causal_features

    norm = s58.jread(s58.CODE / "protocol/E/normalization.json")
    tasks_df = pd.read_csv(R99 / "provenance/ufcg/frozen_tasks.csv")
    assert len(tasks_df) == 108
    # Extract UUIDs (strip "UFCG-V2:" prefix)
    uuid_map = {row.VM: row.VM.split("UFCG-V2:", 1)[1] for row in tasks_df.itertuples(index=False)}
    target_uuids = set(uuid_map.values())
    assert len(target_uuids) == 27

    header, cols, vm_stamps, vm_vals, member_crc = stream_ufcg_utilization(target_uuids)

    # Check raw value scale objectively (percentage 0..100 vs fraction 0..1)
    all_vals = np.concatenate([np.asarray(v, dtype=np.float64) for v in vm_vals.values() if len(v)])
    fin = all_vals[np.isfinite(all_vals)]
    val_stats = dict(count=int(len(fin)), min=float(fin.min()), p50=float(np.median(fin)), p95=float(np.percentile(fin, 95)), max=float(fin.max()))
    print("UFCG raw CPU value stats:", val_stats, flush=True)
    # If dataset records vCPU utilization as fraction in [0, 1] rather than percentage [0, 100], scale by 100
    # Note: check column name AND max value transparently!
    cpu_col_name = header[cols[2]].lower()
    scale_to_pct = 100.0 if (val_stats["max"] <= 1.05 and "pct" not in cpu_col_name and "percent" not in cpu_col_name) else 1.0
    print(f"UFCG unit check: col='{header[cols[2]]}', max={val_stats['max']:.4f}, scale_to_pct={scale_to_pct}", flush=True)

    pref_dir = OUT / "ufcg_prefix"
    fut_dir = OUT / "ufcg_future"
    pref_dir.mkdir(parents=True, exist_ok=True)
    fut_dir.mkdir(parents=True, exist_ok=True)

    records = []
    for row in tasks_df.itertuples(index=False):
        uid = uuid_map[row.VM]
        stamps = np.asarray(vm_stamps.get(uid, []), dtype=np.int64)
        vals = np.asarray(vm_vals.get(uid, []), dtype=np.float64) * scale_to_pct
        first_end = int(row.first_grid_end)
        T, B, H, K = int(row.T), int(row.B), int(row.H), int(row.K)
        pref_arr = cc99.cutoff_carrier(stamps, vals, first_end, T + 1)
        full_arr = cc99.cutoff_carrier(stamps, vals, first_end, T + B + H)
        assert np.array_equal(pref_arr["timestamp"], full_arr["timestamp"][:T + 1])
        assert np.allclose(pref_arr["raw"], full_arr["raw"][:T + 1], equal_nan=True)

        p_path = pref_dir / f"{row.slug}.bin"
        f_path = fut_dir / f"{row.slug}.bin"
        p_path.write_bytes(pref_arr.tobytes())
        f_path.write_bytes(full_arr.tobytes())

        # Check objective prefix & future eligibility (NO model predictions or labels inspected!)
        ca = dict(VM=row.VM, slug=row.slug, H=H, K=K, T=T, B=B, seed=int(row.seed),
                  prefix_hash=sha_file(p_path), future_hash=sha_file(f_path))
        pref_ok = False
        n_sup = n_val = n_fut = 0
        reason = "ok"
        try:
            pre = prefix_selection(ca, p_path, norm)
            n_sup = int(len(pre["Xs"]))
            n_val = int(len(pre["Xv"]))
            if n_sup == K and n_val >= 50:
                pref_ok = True
            else:
                reason = f"insufficient_prefix(sup={n_sup},val={n_val})"
        except Exception as ex:
            reason = f"prefix_error:{type(ex).__name__}:{ex}"

        # Check future valid window count (valid y only, no values read)
        origins = np.arange(T, T + B)
        y_fut = full_arr["raw"][origins[:, None] + np.arange(1, H + 1), 3]
        n_fut = int(np.all(np.isfinite(y_fut) & (y_fut >= 0), axis=1).sum())
        if pref_ok and n_fut == 0:
            reason = "no_valid_future_windows"
            pref_ok = False

        records.append(dict(
            cohort="ufcg", intake=row.intake, project=row.project, VM=row.VM, slug=row.slug,
            H=H, K=K, T=T, B=B, seed=int(row.seed),
            prefix_path=str(p_path.relative_to(ROOT)), prefix_hash=ca["prefix_hash"],
            future_path=str(f_path.relative_to(ROOT)), future_hash=ca["future_hash"],
            eligible=bool(pref_ok), n_support=n_sup, n_val=n_val, n_future=n_fut, reason=reason,
        ))

    df = pd.DataFrame(records)
    df.to_csv(OUT / "ufcg_cases.csv", index=False)
    elig_proj = int(df[df.eligible]["project"].nunique())
    elig_tasks = int(df["eligible"].sum())
    print(f"UFCG PREPARED: eligible_projects={elig_proj}/27, eligible_tasks={elig_tasks}/108, eligible_deployments={elig_tasks*3}/324", flush=True)
    print(df["reason"].value_counts().to_dict(), flush=True)
    (OUT / "ufcg_prepare_receipt.json").write_text(json.dumps(dict(
        utc=datetime.now(timezone.utc).isoformat(),
        archive_sha=ARCHIVE_SHA, member=TARGET_MEMBER, member_crc=member_crc,
        csv_header=header, value_stats=val_stats, scale_to_pct=scale_to_pct,
        eligible_projects=elig_proj, eligible_tasks=elig_tasks,
    ), indent=2), encoding="utf8")


def prepare_rnd():
    """Prepare the 6 sealed Rnd VMs (491, 492, 494, 496, 497, 499) from frozen rnd.zip."""
    from msa_dti.prefix import prefix_selection, DTYPE
    norm = s58.jread(s58.CODE / "protocol/E/normalization.json")
    six = [491, 492, 494, 496, 497, 499]
    # Locate frozen rnd.zip on VM1
    candidates = [
        R78 / "inputs/gwa_t_12_rnd.zip",
        Path("/data/test_qhyd_1/msa-dti-20261104/bitbrains_bundle_20261104/rnd.zip"),
        R78 / "rnd.zip",
        R78 / "inputs/rnd.zip",
    ]
    rnd_zip = next((p for p in candidates if p.exists()), None)
    if rnd_zip is None:
        # Search under /data/test_qhyd_1 and BASE
        for root_dir in (Path("/data/test_qhyd_1"), BASE):
            hits = list(root_dir.glob("**/rnd.zip"))
            if hits:
                rnd_zip = hits[0]
                break
    if rnd_zip is None:
        print("WARN: rnd.zip not found on VM1; skipping Rnd 6-VM prep", flush=True)
        return
    print("Using frozen rnd.zip:", rnd_zip, "sha:", sha_file(rnd_zip), flush=True)

    # Standard H/K -> (T, B) matching Bitbrains protocol
    hk_tb = {(1, 10): (1552, 627), (1, 20): (1557, 625), (4, 10): (1553, 624), (4, 20): (1559, 621)}
    pref_dir = OUT / "rnd_prefix"
    fut_dir = OUT / "rnd_future"
    pref_dir.mkdir(parents=True, exist_ok=True)
    fut_dir.mkdir(parents=True, exist_ok=True)

    records = []
    with zipfile.ZipFile(rnd_zip) as zf:
        for vm in six:
            member = f"rnd/2013-8/{vm}.csv"
            with zf.open(member) as f:
                next(f)
                lines = [ln for ln in f if ln.strip()]
            vm_id = f"rnd:{vm}"
            for (H, K), (T, B) in hk_tb.items():
                slug = f"rnd{vm}_H{H}_K{K}"
                seed = 2904 + int(hashlib.sha256(vm_id.encode()).hexdigest()[:8], 16) + 37 * H + 53 * K
                # Official Bitbrains native_start = 288
                ns = 288
                seg_full = lines[ns:ns + T + B + H]
                full_bytes = s58.parse_bitlines(seg_full, DTYPE, np)
                pref_bytes = full_bytes[:(T + 1) * DTYPE.itemsize]
                p_path = pref_dir / f"{slug}.bin"
                f_path = fut_dir / f"{slug}.bin"
                p_path.write_bytes(pref_bytes)
                f_path.write_bytes(full_bytes)

                ca = dict(VM=vm_id, slug=slug, H=H, K=K, T=T, B=B, seed=seed,
                          prefix_hash=sha_file(p_path), future_hash=sha_file(f_path))
                pref_ok = False
                n_sup = n_val = n_fut = 0
                reason = "ok"
                try:
                    pre = prefix_selection(ca, p_path, norm)
                    n_sup, n_val = int(len(pre["Xs"])), int(len(pre["Xv"]))
                    if n_sup == K and n_val >= 50:
                        pref_ok = True
                    else:
                        reason = f"insufficient_prefix(sup={n_sup},val={n_val})"
                except Exception as ex:
                    reason = f"prefix_error:{type(ex).__name__}:{ex}"
                rows_arr = np.frombuffer(full_bytes, dtype=DTYPE)
                origins = np.arange(T, T + B)
                y_fut = rows_arr["raw"][origins[:, None] + np.arange(1, H + 1), 3]
                n_fut = int(np.all(np.isfinite(y_fut) & (y_fut >= 0), axis=1).sum())
                if pref_ok and n_fut == 0:
                    pref_ok = False
                    reason = "no_valid_future_windows"
                records.append(dict(
                    cohort="rnd6", intake="2013-08", project=vm_id, VM=vm_id, slug=slug,
                    H=H, K=K, T=T, B=B, seed=seed,
                    prefix_path=str(p_path.relative_to(ROOT)), prefix_hash=ca["prefix_hash"],
                    future_path=str(f_path.relative_to(ROOT)), future_hash=ca["future_hash"],
                    eligible=bool(pref_ok), n_support=n_sup, n_val=n_val, n_future=n_fut, reason=reason,
                ))
    df = pd.DataFrame(records)
    df.to_csv(OUT / "rnd6_cases.csv", index=False)
    print(f"RND6 PREPARED: eligible_vms={df[df.eligible]['VM'].nunique()}/6, eligible_tasks={int(df['eligible'].sum())}/24", flush=True)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    if len(sys.argv) > 1 and sys.argv[1] == "rnd_only":
        prepare_rnd()
    else:
        prepare_ufcg()
        prepare_rnd()
