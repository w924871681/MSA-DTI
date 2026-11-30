"""SSH orchestration. Credentials are read from stdin and never written to disk."""
import sys,json,hashlib,shlex,tarfile,time
from pathlib import Path
import paramiko
R=Path(__file__).resolve().parents[1];O=R/'outputs';mode=sys.argv[1]
auth=json.load(sys.stdin)
c=paramiko.SSHClient();c.load_system_host_keys();c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
c.connect(auth['host'],port=auth['port'],username=auth['user'],password=auth['password'],
    timeout=12,banner_timeout=12,auth_timeout=12,look_for_keys=False,allow_agent=False)
s=c.open_sftp()
def command(text):
    _,out,err=c.exec_command(text,timeout=60);a=out.read().decode();b=err.read().decode();code=out.channel.recv_exit_status()
    if code:raise RuntimeError(dict(code=code,stdout=a,stderr=b))
    return a
def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
if mode=='launch':
    home=s.normalize('.');parent=home+'/msa_dti_paper1';remote=parent+'/r01_20261115_0412'
    for p in [parent,remote]:
        try:s.stat(p)
        except FileNotFoundError:s.mkdir(p)
    conn=dict(host=auth['host'],port=auth['port'],user=auth['user'],remote_dir=remote,
        host_key_sha256=hashlib.sha256(c.get_transport().get_remote_server_key().asbytes()).hexdigest())
    (O/'remote_connection.json').write_text(json.dumps(conn,indent=2))
    print('Uploading frozen inputs and checkpoints',flush=True)
    s.put(str(R/'remote_payload.tar.gz'),remote+'/payload.tar.gz')
    remote_sha=command('sha256sum '+shlex.quote(remote+'/payload.tar.gz')).split()[0]
    assert remote_sha==sha(R/'remote_payload.tar.gz')
    code=f"import tarfile;tarfile.open({remote+'/payload.tar.gz'!r}).extractall({remote!r},filter='data')"
    command('python3 -c '+shlex.quote(code))
    s.put(str(R/'src/remote_master.py'),remote+'/src/remote_master.py')
    command('nohup python3 -B '+shlex.quote(remote+'/src/remote_master.py')+' >'+shlex.quote(remote+'/outputs/master.log')+' 2>&1 < /dev/null &')
    print(json.dumps(dict(launched=True,remote_dir=remote,bundle_sha256=remote_sha)),flush=True)
else:
    conn=json.loads((O/'remote_connection.json').read_bytes());remote=conn['remote_dir']
    with s.open(remote+'/outputs/remote_status.json') as f:status=json.load(f)
    print(json.dumps(status,indent=2),flush=True)
    if mode=='status':
        for stage in ['adapt','evaluate']:
            for i in range(4):
                p=remote+f'/outputs/remote_logs/{stage}_{i}.jsonl'
                try:
                    with s.open(p) as f:lines=f.read().decode().splitlines()
                    if lines:print(stage,i,lines[-1],flush=True)
                except FileNotFoundError:pass
        if status['phase']=='failed':print(command('tail -n 35 '+shlex.quote(remote+'/outputs/master.log')))
    if mode=='collect':
        assert status['phase']=='complete'
        dest=R/'return_results.tar.gz';s.get(remote+'/return_results.tar.gz',str(dest))
        assert sha(dest)==status['package_sha256']
        with tarfile.open(dest) as t:t.extractall(R,filter='data')
        (O/'remote_status_final.json').write_text(json.dumps(status,indent=2))
        # Merge chronological remote events into the local evidence log once.
        events=[]
        for p in (O/'remote_logs').glob('*.jsonl'):
            for line in p.read_text().splitlines():
                x=json.loads(line);x['execution']='vm1';events.append(x)
        events.sort(key=lambda x:x['time'])
        with (O/'logs/events.jsonl').open('a',encoding='utf-8') as f:
            for x in events:f.write(json.dumps(x)+'\n')
        print('Downloaded and verified',status['package_bytes'],'bytes',flush=True)
s.close();c.close()
