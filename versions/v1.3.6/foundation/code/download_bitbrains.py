"""Fetch the provider's original Bitbrains archive and enforce its SHA-256."""
from pathlib import Path
import argparse,hashlib,http.client,json,os,re,tempfile,time,urllib.request
URL='https://atlarge-research.com/gwa-traces/gwa_t_12_fastStorage.zip'
PAGE='https://atlarge-research.com/gwa-t-12/'
EXPECTED='11313f528a0cbcbe57e63162f8ae5a41a9c7e7c1a79872e294ff3c5bbaa2e671'
EXPECTED_SIZE=134047207
RANGE_SIZE=8*1024*1024


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=Path('inputs/fastStorage.zip'))
    parser.add_argument('--resume-from',type=Path,help='Copy and resume a retained .partial file; final SHA-256 is still required.')
    args=parser.parse_args();target=args.output.resolve()
    if target.exists():
        with target.open('rb') as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
        if digest!=EXPECTED:raise ValueError('Existing file differs; it was not modified: '+str(target))
        print('Already verified:',target);return
    target.parent.mkdir(parents=True,exist_ok=True)
    fd,name=tempfile.mkstemp(prefix=target.name+'.',suffix='.partial',dir=target.parent)
    count=0;sha=hashlib.sha256();start=time.time();reported=start;requests=[];etag=None;final_url=URL
    print('Downloading the original Bitbrains archive to',target,flush=True)
    attempts_path=Path(name+'.attempts.json')
    with os.fdopen(fd,'wb') as stream:
        if args.resume_from:
            source=args.resume_from.resolve()
            if source==target or source.stat().st_size>EXPECTED_SIZE:raise ValueError('Invalid partial input')
            with source.open('rb') as old:
                while chunk:=old.read(1024*1024):stream.write(chunk);sha.update(chunk);count+=len(chunk)
            print(f'Copied {count} bytes from retained partial file; original is unchanged',flush=True)
        stalled=0
        while count<EXPECTED_SIZE:
            lo=count;hi=min(lo+RANGE_SIZE,EXPECTED_SIZE)-1
            attempt=dict(start=lo,end=hi,time=time.time())
            try:
                request=urllib.request.Request(URL,headers={'Range':f'bytes={lo}-{hi}','Accept-Encoding':'identity'})
                with urllib.request.urlopen(request,timeout=60) as response:
                    final_url=response.url;attempt.update(http_status=response.status,final_url=final_url)
                    match=re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)',response.headers.get('Content-Range',''))
                    if response.status!=206 or not match or tuple(map(int,match.groups()))!=(lo,hi,EXPECTED_SIZE):
                        raise ValueError('Provider returned an unexpected byte range; retained '+name)
                    current_etag=response.headers.get('ETag')
                    if etag is not None and current_etag!=etag:raise ValueError('Provider archive changed during download')
                    etag=current_etag
                    while count<=hi:
                        chunk=response.read(min(1024*1024,hi+1-count))
                        if not chunk:break
                        stream.write(chunk);sha.update(chunk);count+=len(chunk)
                        now=time.time()
                        if now-reported>=30:
                            print(f'Downloaded {count/1048576:.1f} MiB; elapsed {(now-start)/60:.1f} min',flush=True);reported=now
                    attempt['status']='COMPLETE_RANGE' if count==hi+1 else 'SHORT_READ_RETRY'
            except (OSError,TimeoutError,http.client.IncompleteRead) as exc:
                attempt.update(status='NETWORK_ERROR_RETRY',error=repr(exc))
            finally:
                attempt.update(received=count-lo,ended=time.time());requests.append(attempt);stream.flush()
                attempts_path.write_text(json.dumps(dict(bytes=count,requests=requests),indent=2),encoding='utf-8')
            stalled=stalled+1 if count==lo else 0
            if stalled>=5:raise RuntimeError('Repeated download failure; resume from retained '+name)
            if count<hi+1:
                print(f'Retrying provider download from byte {count}',flush=True);time.sleep(2)
    digest=sha.hexdigest()
    if digest!=EXPECTED:raise ValueError('Provider archive differs; retained incomplete candidate '+name)
    os.link(name,target);Path(name).unlink()
    receipt=dict(provider_page=PAGE,requested_url=URL,final_url=final_url,bytes=count,sha256=digest,seconds=time.time()-start,
        requests=requests,resumed_from=str(args.resume_from) if args.resume_from else None,
        attribution='Acknowledge Bitbrains, the Grid Workloads Archive, and Shen et al., CCGrid 2015, as required by the provider.')
    record=target.with_name(target.name+'.download.json')
    with record.open('x',encoding='utf-8') as f:json.dump(receipt,f,indent=2)
    print('Downloaded and SHA-256 verified:',target)


if __name__=='__main__':main()
