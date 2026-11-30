import argparse,subprocess,sys
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--shard',type=int);a=p.parse_args();r=Path(__file__).parent
kind,h=[('tnas',1),('tnas',4),('hmeta',1),('hmeta',4)][a.shard]
subprocess.run([sys.executable,'-B',str(r/'train.py'),kind,'--h',str(h)],check=True)
subprocess.run([sys.executable,'-B',str(r/'selection.py'),'lead','--shard',str(a.shard)],check=True)
