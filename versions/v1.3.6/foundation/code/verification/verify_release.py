"""Verify public-package hashes without any dependencies beyond Python's standard library."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--frozen-only',action='store_true');args=ap.parse_args()
    inputs=json.loads((ROOT/'audit/FROZEN_INPUTS.json').read_text(encoding='utf8'))
    for row in inputs:
        path=ROOT/row['path']
        if path.stat().st_size!=row['size'] or sha(path)!=row['sha256']:raise ValueError('Frozen input mismatch: '+row['path'])
    print(f'PASS: {len(inputs)} frozen input/evidence files unchanged.')
    if not args.frozen_only:
        count=0
        for line in (ROOT/'SHA256SUMS').read_text(encoding='utf8').splitlines():
            digest,name=line.split('  ',1);path=(ROOT/name).resolve()
            if not path.is_relative_to(ROOT) or sha(path)!=digest:raise ValueError('Manifest mismatch: '+name)
            count+=1
        print(f'PASS: {count} files match the release SHA256 manifest.')
if __name__=='__main__':main()
