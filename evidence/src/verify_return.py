"""Portable byte/UTF-8-path verification, no numerical experiments or network."""
from pathlib import Path
import argparse,hashlib,json,zipfile
ap=argparse.ArgumentParser();ap.add_argument('path',type=Path);a=ap.parse_args();p=a.path
def sha_stream(f):return hashlib.file_digest(f,'sha256').hexdigest()
if p.is_dir():
    expected=(p/'SHA256SUMS').read_text(encoding='utf8').splitlines();errors=[]
    for line in expected:
        h,rel=line.split('  ',1);q=(p/rel).resolve();assert q.is_relative_to(p.resolve()),rel
        with q.open('rb') as f:actual=sha_stream(f)
        if h!=actual:errors.append(rel)
    result=dict(status='PASS' if not errors else 'FAIL',files=len(expected),errors=errors)
else:
    with zipfile.ZipFile(p) as z:
        names=z.namelist();assert len(names)==len(set(names));expected=z.read('SHA256SUMS').decode('utf8').splitlines();errors=[];nonascii=[]
        for line in expected:
            h,rel=line.split('  ',1)
            with z.open(rel) as f:actual=sha_stream(f)
            if h!=actual:errors.append(rel)
        for n in names:
            assert not n.startswith('/') and '..' not in Path(n).parts
            if not n.isascii():nonascii.append(n);assert z.getinfo(n).flag_bits&0x800,n
        assert set(names)=={x.split('  ',1)[1] for x in expected}|{'SHA256SUMS'}
        result=dict(status='PASS' if not errors else 'FAIL',files=len(expected),members=len(names),nonascii_utf8_members=len(nonascii),errors=errors)
print(json.dumps(result,ensure_ascii=False,indent=2));assert result['status']=='PASS'
