"""Verify every fresh-run evidence ZIP and its members without extracting files."""
from pathlib import Path, PurePosixPath
import argparse
import hashlib
import json
import zipfile


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(stream):
    return hashlib.file_digest(stream, 'sha256').hexdigest()


def verify(index_path):
    index_path = Path(index_path).resolve()
    index = json.loads(index_path.read_text(encoding='utf-8'))
    root = index['root']
    require(root == 'MSA-DTI_fresh_run_evidence', 'Unexpected evidence root')
    seen = set()
    total_bytes = 0
    verified_parts = []
    require(bool(index['parts']), 'No evidence ZIPs listed')
    for number, part in enumerate(index['parts'], 1):
        name = part['file']
        require(name == f'MSA-DTI_fresh_run_evidence_part{number:02d}.zip', 'Unexpected part name or order')
        path = index_path.parent / name
        require(path.stat().st_size == part['bytes'], f'Archive size mismatch: {name}')
        with path.open('rb') as stream:
            require(digest(stream) == part['sha256'], f'Archive SHA-256 mismatch: {name}')
        with zipfile.ZipFile(path) as archive:
            names = archive.namelist()
            require(len(names) == len(set(names)), f'Duplicate ZIP entries: {name}')
            manifest_name = f'{root}/manifests/part{number:02d}.json'
            manifest = json.loads(archive.read(manifest_name))
            require(manifest['part'] == number and manifest['total_parts'] == len(index['parts']), 'Inconsistent part manifest')
            rows = manifest['files']
            require(len(rows) == part['files'], f'File count mismatch: {name}')
            expected = {row['member'] for row in rows}
            require(len(expected) == len(rows), f'Duplicate manifest entries: {name}')
            require(set(names) == expected | {manifest_name}, f'Unlisted or missing ZIP members: {name}')
            require(not seen.intersection(expected), f'Overlapping files between parts: {name}')
            for row in rows:
                member = row['member']
                parsed = PurePosixPath(member)
                require(not parsed.is_absolute() and parsed.parts[0] == root and '..' not in parsed.parts and '\\' not in member,
                        f'Unexpected member path: {member}')
                require(archive.getinfo(member).file_size == row['size'], f'Member size mismatch: {member}')
                with archive.open(member) as stream:
                    require(digest(stream) == row['sha256'], f'Member SHA-256 mismatch: {member}')
                total_bytes += row['size']
            seen.update(expected)
        verified_parts.append(dict(file=name, sha256=part['sha256'], verified_files=len(rows)))
        print(f'VERIFIED {name}: {len(rows)} files', flush=True)
    require(len(seen) == index['files'], 'Total file count mismatch')
    require(total_bytes == index['uncompressed_bytes'], 'Total byte count mismatch')
    return dict(status='ALL_ARCHIVES_AND_MEMBERS_SHA256_VERIFIED', files=len(seen),
                uncompressed_bytes=total_bytes, parts=verified_parts,
                scientific_verification_status=index['scientific_verification_status'],
                note='Integrity verification does not establish numerical equivalence or retraining success.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--index', type=Path, required=True)
    parser.add_argument('--report', type=Path, help='Optional new report path; an existing file is never replaced')
    args = parser.parse_args()
    if args.report:
        require(not args.report.exists(), 'Report already exists')
    result = verify(args.index)
    text = json.dumps(result, indent=2)
    if args.report:
        with args.report.open('x', encoding='utf-8') as stream:
            stream.write(text + '\n')
    print(text)


if __name__ == '__main__':
    main()
