import sys,subprocess,os
from pathlib import Path
base=Path(__file__).resolve().parents[1]
(base/'rerun').mkdir(exist_ok=True)
n=int(sys.argv[2])
mode=sys.argv[1]
ps=[]
for j in range(n):
 dest=base/'rerun'/(mode+str(j)+'.log')
 with dest.open('ab') as f:
  ps.append(subprocess.Popen((['taskset','-c',str(j*2)] if os.environ.get('PIN_EVEN_CPUS') else [])+[sys.executable,'-Bu']+([str(base/'src/complete.py')] if mode=='complete' else [str(base/'src/run.py'),mode])+[str(j),str(n)],stdout=f,stderr=subprocess.STDOUT))
codes=[p.wait() for p in ps];print(mode,codes);sys.exit(int(any(codes)))

