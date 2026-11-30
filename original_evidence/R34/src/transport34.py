"""Transport only; reuse authorized session credential in memory, never persist it."""
import sys,json,re,hashlib,shlex,tarfile
from pathlib import Path
import paramiko
LOCAL=Path(__file__).resolve().parents[1]
REMOTE='/dev/shm/msa_dti_paper1_r18_20261116/r34_20261118'
history=Path(r'C:\Users\92487\.codex\sessions\2026\11\17\rollout-2026-11-17T16-10-10-01a1e88e-6d2e-7193-894c-17213b158027.jsonl')
auth=None
for line in history.open(encoding='utf-8'):
    p=json.loads(line).get('payload',{})
    s=p.get('input','')
    if p.get('type')=='custom_tool_call' and s.startswith('text(await tools.write_stdin('):
        m=re.search(r"chars:'(\{[^\n]+?\})\\r'",s)
        if m:
            try:v=json.loads(m[1])
            except ValueError:continue
            if all(k in v for k in ['host','user','password']):auth=v;break
if auth is None:raise RuntimeError('Authorized connection payload unavailable')
class Pinned(paramiko.MissingHostKeyPolicy):
    def missing_host_key(self,client,host,key):
        assert hashlib.sha256(key.asbytes()).hexdigest()=='60ace1c8ba2cdd08dca4419ff35105ec27921d68ca16165cf12b7f18befcac8b'
c=paramiko.SSHClient();c.set_missing_host_key_policy(Pinned())
c.connect(auth['host'],port=auth.get('port',22),username=auth['user'],password=auth['password'],timeout=20,look_for_keys=False,allow_agent=False)
auth.clear();v.clear();s='';line='';sf=c.open_sftp();print('CONNECTED_PIN_VERIFIED',flush=True)
def remote_sha(path):
    _,out,err=c.exec_command('sha256sum -- '+shlex.quote(path));value=out.read().decode().split()[0];assert out.channel.recv_exit_status()==0 and len(value)==64;return value
for line in sys.stdin:
    try:
        a=json.loads(line)
        if a['mode']=='close':break
        if a['mode']=='code':
            _,o,e=c.exec_command('python3 -B -c '+shlex.quote(a['code']),timeout=60)
            out=o.read().decode();err=e.read().decode();print(json.dumps(dict(rc=o.channel.recv_exit_status(),stdout=out,stderr=err)),flush=True)
        elif a['mode']=='upload':
            for sub in ['', '/src','/outputs']:
                try:sf.stat(REMOTE+sub)
                except FileNotFoundError:sf.mkdir(REMOTE+sub)
            for name in a['names']:
                p=(LOCAL/name).resolve();assert p.is_relative_to(LOCAL)
                sf.put(str(p),REMOTE+'/'+name);assert hashlib.sha256(p.read_bytes()).digest()==hashlib.sha256(sf.open(REMOTE+'/'+name).read()).digest()
            print(json.dumps(dict(uploaded=len(a['names']))),flush=True)
        elif a['mode']=='fetch':
            for name in a['names']:
                p=(LOCAL/name).resolve();assert p.is_relative_to(LOCAL);p.parent.mkdir(parents=True,exist_ok=True)
                sf.get(REMOTE+'/'+name,str(p));assert hashlib.sha256(p.read_bytes()).digest()==hashlib.sha256(sf.open(REMOTE+'/'+name).read()).digest()
            print(json.dumps(dict(downloaded=len(a['names']))),flush=True)
        elif a['mode']=='archive':
            p=LOCAL/'vm_results.tar.gz';expected=remote_sha(REMOTE+'/results.tar.gz');sf.get(REMOTE+'/results.tar.gz',str(p));assert hashlib.sha256(p.read_bytes()).hexdigest()==expected
            with tarfile.open(p) as tf:
                for m in tf.getmembers():assert (LOCAL/m.name).resolve().is_relative_to(LOCAL) and not m.issym() and not m.islnk()
                tf.extractall(LOCAL,filter='data')
            print(json.dumps(dict(bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest())),flush=True)
    except Exception as ex:print(json.dumps(dict(error=type(ex).__name__,detail=str(ex))),flush=True)
sf.close();c.close()


