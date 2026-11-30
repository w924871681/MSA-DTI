"""R44. Only read the sealed R43 predictions to produce new decisions."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs'
PARENT = ROOT.parent / 'r43_samepair_20261119'
KEY = ['sh', 'stage', 'slug', 'bi']
ARMS = ['Match', 'Mean', 'Direct', 'Prefix']

def read(p):
    return pd.read_csv(p, float_precision='round_trip')

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def guarded_pick(incumbent, challenger, challenger_margin):
    return challenger if challenger != incumbent and challenger_margin > 0 else incumbent

def main():
    OUT.mkdir(exist_ok=True)
    inputs = json.loads((PARENT/'outputs/decision_seal.json').read_text())
    for name, sig in inputs.items():
        assert digest(PARENT/name) == sig, name
    edges = read(PARENT/'outputs/edges.csv.gz').set_index(KEY+['i','j'])
    choices = read(PARENT/'outputs/decisions.csv')
    assert len(choices)==1920 and not choices.duplicated(KEY+['scope']).any()
    rows = []
    for t in choices.itertuples():
        key=tuple(getattr(t,k) for k in KEY)
        opts=set(map(int,t.options.split()))
        for arm in ARMS:
            orig, top = t.PairKNN, getattr(t,arm)
            assert {orig,top}<=opts
            margin=0.
            if orig!=top:
                i,j=sorted([orig,top])
                margin=edges.at[(*key,i,j),arm]*(1 if top==i else -1)
                assert np.isfinite(margin)
            pick=guarded_pick(orig,top,margin)
            rows.append([*key,t.scope,t.VM,arm,orig,top,margin,pick])
    path=OUT/'decisions.csv.gz'
    df=pd.DataFrame(rows,columns=KEY+['scope','VM','arm','orig','top','margin','pick'])
    df.to_csv(path,index=False)
    members=[path,Path(__file__),ROOT/'src/evaluate.py',ROOT/'protocol.md']
    with (OUT/'seal.json').open('x') as f:
        json.dump({str(p.relative_to(ROOT)):digest(p) for p in members},f,indent=2)
    print('sealed',len(df),'decisions',digest(path))
if __name__=='__main__':main()
