"""Export the 66-model development validation panel from the frozen Bitbrains experiment.

Only development prefixes, model weights, validation files, and source/protocol
metadata are read. Later evaluation windows and their labels are not inputs.
"""
import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile

import numpy as np


FIELDS = ['vm', 'horizon', 'support', 'arch_id', 'validation_mse', 'params',
          'operations', 'n_validation', 'source_sha256', 'adapted_tensor_sha256',
          'validation_npz_sha256', 'adapted_checkpoint_sha256']


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def sha(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def prefix_labels(path, case):
    """Rebuild the validation origins/labels from the sealed prefix, not from future data."""
    horizon, k, last = case['H'], case['K'], case['T']
    dtype = np.dtype([('timestamp', '<i8'), ('raw', '<f8', (10,))])
    require(path.stat().st_size == (last + 1) * dtype.itemsize, f'Incomplete prefix {path}')
    raw = np.fromfile(path, dtype=dtype)['raw']
    # Original prefix.py: the validation history starts directly after the support segment.
    validation_start = 96 + horizon + k - 1
    origins = np.arange(validation_start + 95, last + 1 - horizon, dtype=np.int64)
    cpu = raw[origins[:, None] + np.arange(1, horizon + 1), 3]
    valid = np.all(np.isfinite(cpu) & (cpu >= 0), axis=1)
    origins, labels = origins[valid], (cpu[valid] / 100).astype(np.float32)
    require(len(origins) > 0 and origins[-1] + horizon == last, f'Invalid label endpoint {path}')
    return origins, labels


def verify_source(root, case_vms):
    base = root / 'results'
    lock_hash = sha(base / 'BITBRAINS_INPUT_LOCK.json')
    source_vms = sorted({r['VM'] for r in read_json(base / 'SOURCE_TASKS_LOCK.json')['records']})
    require(len(source_vms) == 20 and not set(source_vms).intersection(case_vms), 'Source and A VM roles overlap or are incomplete')
    sources, manifests = {}, {}
    for horizon in [1, 4]:
        manifest = base / 'source_assets' / f'c1_H{horizon}.json'
        data = read_json(manifest)
        require(data['source_only'] and data['source_input_sha256'] == lock_hash, 'Wrong source lock')
        require(set(data['states']) == {str(i) for i in range(66)}, f'Incomplete source manifest {manifest}')
        manifests[manifest.relative_to(root).as_posix()] = sha(manifest)
        for i in range(66):
            path = base / 'source_assets' / 'c1' / f'H{horizon}' / f'A{i}.pt'
            actual = sha(path)
            require(actual == data['states'][str(i)]['sha256'], f'Source mismatch {path}')
            sources[i, horizon] = actual
    return sources, manifests, source_vms


def export_case(root, case, sources):
    vm, horizon, support = case['VM'], case['H'], case['K']
    slug = case['slug']
    require(slug == f"vm{int(vm.split(':')[1])}_H{horizon}_K{support}", 'Unexpected case slug')
    folder = root / 'results' / 'diagnostics' / 'screen' / slug
    summaries = folder / 'candidates.json'
    receipt = folder / 'adaptation.json'
    cached, seal = read_json(summaries), read_json(receipt)
    require(cached['case'] == case and cached['future_access'] is False, f'Wrong prefix/source role {slug}')
    require(seal['status'] == 'PASS' and seal['access']['denied'] == [], f'Failed original run {slug}')
    require(sha(summaries) == seal['files']['candidates.json'], f'Candidate record checksum mismatch {slug}')
    rows = {r['token']: r for r in cached['rows']}
    require(len(rows) == len(cached['rows']) == 67 and set(rows) == {f'C1_A{i}' for i in range(66)} | {'PT_A57_ref'}, f'Unexpected candidates {slug}')
    prefix = root / 'data' / 'prefix' / slug / 'prefix.bin'
    origins, labels = prefix_labels(prefix, case)
    panel = []
    for i in range(66):
        token = f'C1_A{i}'
        row = rows[token]
        require(row['steps'] == 50 and row['arch_index'] == i and row['state_file'] == token + '.pt', f'Wrong adaptation or identity {slug}/{token}')
        require(row['source_sha256'] == sources[i, horizon], f'Wrong source weights {slug}/{token}')
        checkpoint = folder / row['state_file']
        ck_digest = sha(checkpoint)
        require(ck_digest == row['state_sha256'] == seal['files'][checkpoint.name], f'Adapted weights mismatch {checkpoint}')
        path = folder / (token + '.validation.npz')
        with path.open('rb') as raw:
            npz = raw.read()
        bundle_digest = hashlib.sha256(npz).hexdigest()
        require(bundle_digest == seal['files'][path.name], f'Validation checksum mismatch {path}')
        with np.load(io.BytesIO(npz), allow_pickle=False) as data:
            require(np.array_equal(data['origins'], origins) and np.array_equal(data['targets'], labels), f'Nonmatching validation targets or timestamps {path}')
            pred = data['predictions']
            require(pred.shape == labels.shape and np.isfinite(pred).all(), f'Invalid predictions {path}')
            losses = np.square(pred.astype(np.float64) - labels.astype(np.float64)).mean(axis=1)
            mse = float(losses.mean())
            require(np.array_equal(losses, data['losses']) and mse == row['validation_mean'] and 0 < mse < float('inf'), f'Validation MSE mismatch {path}')
        require(row['params'] > 0 and row['operations'] > 0, f'Invalid resource record {slug}/{token}')
        panel.append([vm, horizon, support, i, repr(mse), row['params'], row['operations'],
                      len(origins), sources[i, horizon], row['tensor_sha256'], bundle_digest, ck_digest])
    return panel, dict(case_id=case['case_id'], slug=slug, seed=case['seed'],
                       raw_member=case['raw_member'], raw_member_sha256=case['member_sha256'],
                       prefix_sha256=sha(prefix), prefix_last_record=case['T'],
                       validation_windows=len(origins), original_receipt_sha256=sha(receipt),
                       candidate_summary_sha256=sha(summaries))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment-root', type=Path, required=True)
    parser.add_argument('--protocol', type=Path, required=True)
    parser.add_argument('--out-dir', type=Path, required=True)
    args = parser.parse_args()
    root = args.experiment_root.resolve(strict=True)
    out = args.out_dir.resolve()
    require(not out.is_relative_to(root), 'Keep new outputs outside the frozen experiment')
    vms = read_json(args.protocol)['vm_ids']
    require(len(vms) == len(set(vms)) == 20, 'The A protocol must name 20 unique VMs')
    manifest = root / 'protocol' / 'development_prefix_tasks.json'
    cases = read_json(manifest)['cases']
    keys = {(v, h, k) for v in vms for h in (1, 4) for k in (10, 20)}
    require(len(cases) == len(keys) and {(c['VM'], c['H'], c['K']) for c in cases} == keys and all(c['role'] == 'development' for c in cases), 'Historical development cohort does not match the A protocol')
    sources, manifests, source_vms = verify_source(root, vms)
    csv_text = io.StringIO(newline='')
    writer = csv.writer(csv_text, lineterminator='\n')
    writer.writerow(FIELDS)
    receipts, resource_profiles = [], {}
    for case in sorted(cases, key=lambda c: (int(c['VM'].split(':')[1]), c['H'], c['K'])):
        rows, receipt = export_case(root, case, sources)
        for row in rows:
            key = (row[3], row[1])
            require(resource_profiles.setdefault(key, row[5:7]) == row[5:7], f'Inconsistent resource profile {key}')
        writer.writerows(rows)
        receipts.append(receipt)
    content = csv_text.getvalue().encode('utf-8')
    source_files = ['results/BITBRAINS_INPUT_LOCK.json', 'results/SOURCE_TASKS_LOCK.json',
                    'results/verification/development_prefixes.json', 'protocol/development_prefix_tasks.json',
                    'src/msa_dti/diagnostics.py', 'src/msa_dti/prefix.py', 'src/msa_dti/source_training.py',
                    'data/bitbrains/data/source_normalization.json']
    provenance = dict(protocol_sha256=sha(args.protocol), original_code_and_manifest_sha256={**manifests, **{n: sha(root / n) for n in source_files}},
                      source_vm_ids=source_vms, a_vm_ids=vms, archive_sha256_from_frozen_lock=read_json(root / source_files[0])['archive_sha256'],
                      tasks=len(receipts), candidates=66, validation_files_checked=len(receipts)*66,
                      adapted_checkpoint_files_checked=len(receipts)*66, unique_source_checkpoint_files_checked=len(sources),
                      max_abs_mse_difference=0.0, all_validation_targets_rebuilt_from_prefix=True,
                      tips='The original computation used diagnostics.adapt(screen), 50 full-support SGD updates, lr=0.01, clip=1. PT_A57_ref is an extra historical control and is excluded. No future, calibration, or evaluation labels were opened. Adapted tensor hashes are transcribed from the checksummed original records; the actual serialized checkpoint file bytes were independently hashed.',
                      validation_csv_sha256=hashlib.sha256(content).hexdigest(), prefix_receipts=receipts)
    payloads = {'validation_mse.csv': content, 'validation_provenance.json': (json.dumps(provenance, indent=2, ensure_ascii=False) + '\n').encode('utf-8')}
    out.mkdir(parents=True, exist_ok=True)
    for name, data in payloads.items():
        target = out / name
        require(not target.exists() or target.read_bytes() == data, f'Different output already exists: {target}')
    with tempfile.TemporaryDirectory(dir=out) as scratch:
        for name, data in payloads.items():
            target = out / name
            if not target.exists():
                stage = Path(scratch) / name
                stage.write_bytes(data)
                os.replace(stage, target)
    print(f"PASS: {len(receipts)} development tasks, {66*len(receipts)} validation panels; {provenance['validation_csv_sha256']}")


if __name__ == '__main__':
    main()
