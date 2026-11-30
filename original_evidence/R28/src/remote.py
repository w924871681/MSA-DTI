"""Transport only; credentials are supplied through stdin and never saved."""
import sys,json,hashlib,shlex,tarfile,time
from pathlib import Path
import paramiko
ROOT=Path(__file__).resolve().parents[1]
REMOTE='/dev/shm/msa_dti_paper1_r18_20261116/r28_20261117'
PIN='60ace1c8ba2cdd08dca4419ff35105ec27921d68ca16165cf12b7f18befcac8b'
class Pinned(paramiko.MissingHostKeyPolicy):
    def missing_host_key(self,client,host,key):
        if hashlib.sha256(key.asbytes()).hexdigest()!=PIN:raise RuntimeError('SSH host identity mismatch')
a=json.load(sys.stdin);mode=sys.argv[1]
c=paramiko.SSHClient();c.set_missing_host_key_policy(Pinned())
c.connect(a['host'],port=a['port'],username=a['user'],password=a['password'],timeout=25,look_for_keys=False,allow_agent=False)
s=c.open_sftp()
def command(cmd):
    _,out,err=c.exec_command(cmd,timeout=60)
    result=out.read().decode();error=err.read().decode();rc=out.channel.recv_exit_status()
    print(result,end='')
    if error:print(error,file=sys.stderr)
    if rc:raise RuntimeError('Remote exit '+str(rc))
if mode=='code':command('python3 -B -c '+shlex.quote(a['code']))
elif mode=='push':
    receipt=[]
    for name in a['names']:
        p=(ROOT/name).resolve();assert p.is_relative_to(ROOT.resolve()) and p.is_file()
        dst=REMOTE+'/'+p.relative_to(ROOT).as_posix();s.put(str(p),dst)
        digest=hashlib.sha256(p.read_bytes()).hexdigest();assert hashlib.sha256(s.open(dst).read()).hexdigest()==digest
        receipt.append(dict(path=name,sha256=digest))
    (ROOT/'outputs'/f'push_receipt_{int(time.time())}.json').write_text(json.dumps(receipt,indent=2))
    print(json.dumps(dict(pushed=len(receipt))))
elif mode=='upload':
    for sub in ['', '/src','/inputs','/outputs']:
        try:s.stat(REMOTE+sub)
        except FileNotFoundError:s.mkdir(REMOTE+sub)
    files=[p for folder in ['src'] for p in sorted((ROOT/folder).glob('*')) if p.is_file() and p.name!='remote.py']+sorted(ROOT.glob('*.md'))+[ROOT/'protocol.json']
    receipt=[]
    for p in files:
        dst=REMOTE+'/'+p.relative_to(ROOT).as_posix();s.put(str(p),dst)
        digest=hashlib.sha256(p.read_bytes()).hexdigest()
        assert hashlib.sha256(s.open(dst).read()).hexdigest()==digest
        receipt.append(dict(local=str(p),remote=dst,sha256=digest))
    (ROOT/'outputs'/f'upload_receipt_{int(time.time())}.json').write_text(json.dumps(receipt,indent=2))
    print(json.dumps(dict(uploaded=len(receipt))))
elif mode=='fetch':
    names=a.get('names',[])
    if names:
        for name in names:
            dest=(ROOT/'outputs'/name).resolve();assert dest.is_relative_to((ROOT/'outputs').resolve())
            dest.parent.mkdir(parents=True,exist_ok=True);s.get(REMOTE+'/outputs/'+name,str(dest))
        print(json.dumps(dict(downloaded=len(names))))
    else:
        manifest_name=a.get('manifest','result_manifest.json');archive_name=a.get('archive','results.tar.gz')
        assert Path(manifest_name).name==manifest_name and Path(archive_name).name==archive_name
        manifest=json.loads(s.open(REMOTE+'/'+manifest_name).read());dest=ROOT/('vm_'+archive_name)
        s.get(REMOTE+'/'+archive_name,str(dest));assert hashlib.sha256(dest.read_bytes()).hexdigest()==manifest['sha256']
        with tarfile.open(dest) as tf:
            for m in tf.getmembers():
                target=(ROOT/m.name).resolve()
                assert target.is_relative_to(ROOT.resolve()) and not m.issym() and not m.islnk()
            if a.get('extract',True):tf.extractall(ROOT,filter='data')
        receipt='transfer_receipt.json' if archive_name=='results.tar.gz' else 'transfer_receipt_'+Path(archive_name).name.replace('.tar.gz','')+'.json'
        (ROOT/'outputs'/receipt).write_text(json.dumps(manifest,indent=2))
        print(json.dumps(manifest))
else:raise ValueError(mode)
c.close()





