from solver34 import *
import argparse

class Runner:
    def __init__(self,sh):
        self.sh=sh;self.rows=load_rows(sh,'C');self.q=quality_C(self.rows);self.ids=tuple(range(20));assert len(self.rows)==20
        self.h=HK[sh][0];self.orders=[priority(self.h,b) for b in range(3)];self.models={};self.pred={};self.fits={};self.tunes={}
        self.mroot=OUT/'models'/f'sh{sh}';self.froot=OUT/'fits'/f'sh{sh}';self.counts=dict(models=0,predictions=0,fits=0,tunes=0)
    def model(self,ids):
        ids=tuple(sorted(ids))
        if ids not in self.models:
            p=self.mroot/(key(ids)+'.npz');m=BankModel(self.rows,self.q,ids)
            if p.exists():m.restore(p)
            else:m.fit_direct();m.save(p)
            self.models[ids]=m;self.counts['models']+=1
        return self.models[ids]
    def predict(self,ids,i):
        ids=tuple(sorted(ids));assert i not in ids;k=(ids,i)
        if k not in self.pred:self.pred[k]=self.model(ids).all_slopes(self.rows[i]);self.counts['predictions']+=1
        return self.pred[k]
    def score(self,pred,spec,row):
        base=np.tile(row['b'],(3,1))
        return base if spec['kind']=='base' else base+spec['alpha']*pred[spec['kind']][spec['index']]
    def metrics(self,scores,i,cs):
        idx=[BANK.index(choose(scores[b],self.h,CAPS[b])) for b in range(3)];risk=float(np.mean(self.q[i,idx]/cs));pair=0.;oracle=0.
        for bi,ids in enumerate(self.orders):
            ii,jj=np.triu_indices(len(ids),1);e=scores[bi,ids]-self.q[i,ids]
            if len(ii):pair+=float(np.mean(((e[ii]-e[jj])/cs[bi])**2))/3
            oracle+=float(self.q[i,ids].min()/cs[bi])/3
        return dict(risk=risk,regret=risk-oracle,pair=pair,choices=idx)
    def fit(self,ids):
        ids=tuple(sorted(ids));tag=key(ids);path=self.froot/(tag+'.json')
        if ids in self.fits:return self.fits[ids]
        if path.exists():
            obj=read(path);assert obj['ids']==list(ids);self.fits[ids]=obj;return obj
        tic=time.time();rows=[self.rows[i] for i in ids];q=self.q[list(ids)];cs=constants(q,rows);base=np.stack([r['b'] for r in rows])
        bundles=[self.predict([j for j in ids if j!=i],i) for i in ids];arrays=dict(quality=q,base=base,scales=cs);cals={}
        for kind in ('kernel','knn','direct','blind'):
            slopes=np.stack([v[kind] for v in bundles],axis=1);arrays[kind]=slopes
            cals[kind]=[solve(base,sl,q,cs,self.orders) for sl in slopes]
        old=pick(cals['kernel'],range(125),0,'kernel');winners={f:[] for f in FAMILIES}
        for li in range(len(LAMBDAS)):
            for name,kind,indices in [('JointPair','kernel',range(125)),('IsotropicPair','kernel',iso_indices()),('PairKNNPair','knn',range(5)),('DirectBiasPair','direct',range(3)),('AmplitudeOnly','kernel',[old['index']]),('TargetBlindPair','blind',range(125))]:
                winners[name].append(pick(cals[kind],indices,li,kind))
        self.froot.mkdir(parents=True,exist_ok=True);np.savez_compressed(path.with_suffix('.npz'),**arrays)
        provenance=[dict(query=i,history=[j for j in ids if j!=i],model=receipt(self.mroot/(key([j for j in ids if j!=i])+'.npz'))) for i in ids]
        obj=dict(ids=ids,objects=[str(r['VM']) for r in rows],scales=cs,calibrations=cals,winners=winners,old_relation=old,provenance=provenance,arrays=receipt(path.with_suffix('.npz')),seconds=time.time()-tic)
        write(path,obj);self.fits[ids]=obj;self.counts['fits']+=1
        log('fit_complete',shard=self.sh,n=len(ids),fit_count=self.counts['fits'],seconds=obj['seconds'],models=len(self.models),pair_winner=[winners['JointPair'][li]['index'] for li in range(4)])
        return obj
    def tune(self,ids):
        ids=tuple(sorted(ids));tag=key(ids);path=OUT/'tuning'/f'sh{self.sh}_{tag}.json'
        if ids in self.tunes:return self.tunes[ids]
        if path.exists():obj=read(path);assert obj['ids']==list(ids);self.tunes[ids]=obj;return obj
        cs=constants(self.q[list(ids)],[self.rows[i] for i in ids]);records=[]
        for v in ids:
            rest=[i for i in ids if i!=v];fit=self.fit(rest);pred=self.predict(rest,v);base=np.tile(self.rows[v]['b'],(3,1));rec=dict(query=v,history=rest,base=self.metrics(base,v,cs),methods={})
            for name in FAMILIES:
                rec['methods'][name]=[]
                for li,spec in enumerate(fit['winners'][name]):
                    sc=self.score(pred,spec,self.rows[v]);rec['methods'][name].append(dict(**self.metrics(sc,v,cs),spec=spec,fit=receipt(self.froot/(key(rest)+'.json'))))
            records.append(rec)
        selection={};family_risk={'Response':float(np.mean([r['base']['risk'] for r in records]))}
        for name in FAMILIES:
            risks=np.mean([[r['risk'] for r in rec['methods'][name]] for rec in records],axis=0)
            li=min(range(4),key=lambda j:(round(float(risks[j]),10),j));selection[name]=dict(lambda_index=li,pair_lambda=LAMBDAS[li],risks=risks,risk=float(risks[li]));family_risk[name]=float(risks[li])
        ss=min(SIMPLE_ORDER,key=lambda f:(round(family_risk[f],10),SIMPLE_ORDER.index(f)));fs=min(FULL_ORDER,key=lambda f:(round(family_risk[f],10),FULL_ORDER.index(f)))
        obj=dict(ids=ids,scales=cs,records=records,selection=selection,family_risks=family_risk,selectors=dict(SimpleSelector=ss,FullSelector=fs));write(path,obj);self.tunes[ids]=obj;self.counts['tunes']+=1
        log('tune_complete',shard=self.sh,n=len(ids),selectors=obj['selectors'],lambdas={f:selection[f]['pair_lambda'] for f in FAMILIES});return obj
    def specs(self,ids):
        tune=self.tune(ids);fit=self.fit(ids);specs={'Response':dict(kind='base',alpha=0.,index=-1,theta=None,pair_lambda=0.)}
        for f in FAMILIES:specs[f]=fit['winners'][f][tune['selection'][f]['lambda_index']]
        return tune,specs
    def run(self):
        tic=time.time();outer=[];cs=constants(self.q,self.rows)
        for j in self.ids:
            ids=[i for i in self.ids if i!=j];tune,specs=self.specs(ids);pred=self.predict(ids,j);rec=dict(query=j,object=str(self.rows[j]['VM']),fit_ids=ids,selectors=tune['selectors'],methods={})
            for f,spec in specs.items():
                sc=self.score(pred,spec,self.rows[j]);rec['methods'][f]=dict(**self.metrics(sc,j,cs),scores=sc,spec=spec)
            for f,origin in tune['selectors'].items():rec['methods'][f]=dict(**rec['methods'][origin],origin=origin)
            outer.append(rec);write(OUT/f'outer_{self.sh}.json',outer);log('outer_complete',shard=self.sh,done=len(outer),selectors=tune['selectors'])
        tune,specs=self.specs(self.ids);model=self.model(self.ids);raw=[];details=[]
        for stage in ('D','E','azure'):
            for row in load_rows(self.sh,stage):
                info=dict(stage=stage,slug=row['slug'],VM=str(row['VM']),H=row['case']['H'],K=row['case']['K'],shard=self.sh);pred=model.all_slopes(row);rr={}
                for f,spec in specs.items():
                    sc=self.score(pred,spec,row);rr[f]=dict(**info,method=f,origin=f,scores=sc,choices=[choose(sc[b],self.h,CAPS[b]) for b in range(3)],alpha=spec['alpha'],effective_alpha=spec['alpha'],theta=spec['theta'],pair_lambda=spec['pair_lambda'],kind=spec['kind'],index=spec['index'])
                    if spec['kind']!='base':
                        for atom in model.details(row,spec['kind'],spec['index']):details.append(dict(**atom,**info,method=f,alpha=spec['alpha'],pair_lambda=spec['pair_lambda']))
                sc=np.tile(row['poly'][:,0],(3,1));rr['NTK-P']=dict(**info,method='NTK-P',origin='NTK-P',scores=sc,choices=[choose(sc[b],self.h,CAPS[b]) for b in range(3)],alpha=0.,effective_alpha=0.,theta=None,pair_lambda=0.)
                for f,origin in tune['selectors'].items():rr[f]=dict(rr[origin],method=f,origin=origin)
                raw.extend(rr.values())
        write(OUT/f'scores_{self.sh}.json',raw);write(OUT/f'details_{self.sh}.json',details)
        write(OUT/f'final_{self.sh}.json',dict(specs=specs,selectors=tune['selectors'],tuning=receipt(OUT/'tuning'/f'sh{self.sh}_{key(self.ids)}.json'),fit=receipt(self.froot/(key(self.ids)+'.json')),counts=self.counts,seconds=time.time()-tic))
        write(OUT/f'sealed_{self.sh}.json',dict(status='SEALED',scores=receipt(OUT/f'scores_{self.sh}.json'),details=receipt(OUT/f'details_{self.sh}.json'),protocol=receipt(ROOT/'protocol.json'),target_quality_read=False));log('complete',shard=self.sh,seconds=time.time()-tic,selectors=tune['selectors'],counts=self.counts)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--shard',type=int,required=True);args=ap.parse_args();assert not (OUT/f'sealed_{args.shard}.json').exists(),'sealed round cannot be overwritten';Runner(args.shard).run()
