"""Post-training comparison only: archived results never initialize new training."""
from common import *
import pandas as pd
DATA=OUT/'publication_data';REF=CODE/'data';DEST=OUT/'comparison'

def compare_csv(name,keys,*,method_map=None,subset=False):
    old=pd.read_csv(REF/name);new=pd.read_csv(DATA/name)
    if method_map:new['method']=new['method'].replace(method_map)
    assert not old.duplicated(keys).any(),(name,'old duplicated keys')
    assert not new.duplicated(keys).any(),(name,'new duplicated keys')
    old=old.set_index(keys).sort_index();new=new.set_index(keys).sort_index();common=old.index.intersection(new.index)
    expected_rows={'primary_baselines.csv':21,'same_bank_control.csv':15,'primary_task_scores.csv':5040,
                   'pairwise_comparisons.csv':62,'unified_benchmark_summary.csv':126}
    if name in expected_rows:assert len(common)==expected_rows[name],(name,'current-paper coverage mismatch',len(common),expected_rows[name])
    missing=old.index.difference(new.index);added=new.index.difference(old.index)
    if subset:
        # Older CSVs include research variants that are absent from the current paper.
        old=old.loc[common];new=new.loc[common]
    else:assert not len(missing) and not len(added),(name,len(missing),len(added))
    a,b=old.loc[common],new.loc[common];fields=[];differences=[]
    # Historical heterogeneous training metadata is not a publication outcome.
    # Fresh per-method traces/seals retain its current-run counterpart separately.
    excluded={'state_sha256','fresh_validation_mse','selection_basis','provenance','score',
              'validation_selected','validation_reference','guard_fallback'} if name=='primary_task_scores.csv' else set()
    missing_columns=set(a.columns)-set(b.columns)-excluded
    assert not missing_columns,(name,'missing publication columns',sorted(missing_columns))
    cols=list(a.columns.intersection(b.columns))
    assert cols,(name,'no comparable columns')
    # Some archived baseline rows omit counts/resources. Newly measured metadata
    # can fill those blanks; every metadata value present in the archive still
    # must agree exactly. Missing metrics and N/F results are never exempted.
    metadata={'n_valid','params','mops'} if name=='primary_task_scores.csv' else set()
    for col in cols:
        x,y=a[col],b[col]
        filled=x.isna()&y.notna() if col in metadata else pd.Series(False,index=x.index)
        if col in metadata:
            supplied=pd.to_numeric(y,errors='coerce');assert supplied.notna().all() and (supplied>0).all(),(name,col,'fresh metadata must be complete and positive')
        x,y=x[~filled],y[~filled];xx=pd.to_numeric(x,errors='coerce');yy=pd.to_numeric(y,errors='coerce')
        numeric=xx.notna()&yy.notna();xn,yn=xx[numeric].to_numpy(float),yy[numeric].to_numpy(float)
        close=(xn==yn) if col in metadata else np.isclose(xn,yn,rtol=1e-6,atol=1e-11);delta=np.abs(xn-yn)
        remaining=~numeric;strings=(x[remaining].fillna('<NA>').astype(str)==y[remaining].fillna('<NA>').astype(str)).to_numpy()
        n_bad=int((~close).sum()+(~strings).sum())
        fields.append(dict(column=col,numeric_rows=len(xn),non_numeric_rows=int(remaining.sum()),previously_missing_metadata_filled=int(filled.sum()),max_absolute_difference=float(delta.max(initial=0)),max_relative_difference=float(np.max(delta/np.maximum(np.abs(xn),1e-15),initial=0)),outside_tolerance=n_bad))
        for index in x.index[numeric][~close][:20]:differences.append(dict(key=list(index) if isinstance(index,tuple) else index,column=col,reference=float(xx.loc[index]),new=float(yy.loc[index])))
    return dict(file=name,reference_sha256=file_hash(REF/name),new_sha256=file_hash(DATA/name),compared_rows=len(common),missing_old_rows=len(missing),new_extra_rows=len(added),subset_comparison=subset,excluded_historical_metadata_columns=sorted(set(a.columns)-set(b.columns)),columns=fields,examples=differences,status='PASS' if all(r['outside_tolerance']==0 for r in fields) else 'DIFFERENCES')

def json_numbers(a,b,path=''):
    rows=[]
    if isinstance(a,dict):
        assert isinstance(b,dict) and set(a).issubset(b),(path,'missing reference fields',set(a)-set(b) if isinstance(b,dict) else type(b).__name__)
        for key in a:
            rows.extend(json_numbers(a[key],b[key],path+'/'+str(key)))
    elif isinstance(a,list):
        assert len(a)==len(b),(path,len(a),len(b))
        for i,(x,y) in enumerate(zip(a,b)):rows.extend(json_numbers(x,y,path+'/'+str(i)))
    elif isinstance(a,(int,float)) and not isinstance(a,bool):
        close=bool(np.isclose(a,b,rtol=1e-6,atol=1e-11));rows.append(dict(path=path,reference=a,new=b,absolute_difference=abs(a-b),within_tolerance=close))
    elif isinstance(a,(str,bool)) or a is None:assert a==b,(path,a,b)
    return rows

def main():
    assert read(OUT/'publication_data_receipt.json')['frozen_results_used_as_inputs'] is False
    checks=[]
    for name,keys in [('deployment_events_720.csv.gz',['stage','slug','H','K','budget']),('external_deployments.csv.gz',['cohort','project','slug','H','K','budget']),('coupling_matrix_risk.csv',['selector','instantiation'])]:checks.append(compare_csv(name,keys))
    for name in ('primary_baselines.csv','same_bank_control.csv'):checks.append(compare_csv(name,['method','budget'],subset=True))
    checks.append(compare_csv('pairwise_comparisons.csv',['group','new','ref']))
    checks.append(compare_csv('unified_benchmark_summary.csv',['stage','budget','method'],subset=True))
    methods={'H-Meta-NAS-style（修正）':'H-Meta-NAS-shared','Reuse-Aware-style':'RA-direct','PAVE-style':'PAVE-formula','LEAD-style（完整NTK）':'LEAD-full-NTK','全部适配后验证':'Full-validation'}
    checks.append(compare_csv('primary_task_scores.csv',['stage','slug','H','K','budget','method'],method_map=methods,subset=True))
    checks.append(compare_csv('external_prospective_summary.csv',['cohort','budget','method']))
    old=read(REF/'sensitivity_summary.json');new=read(DATA/'sensitivity_summary.json');sensitivity=[]
    for key in ('hist_sensitivity','single_cap','family_fidelity','channel_criteria'):sensitivity.extend(json_numbers(old[key],new[key],key))
    import compare_diagnostics
    diagnostic=compare_diagnostics.compare()
    status='PASS_WITHIN_REPORTED_TOLERANCE' if all(r['status']=='PASS' for r in checks+diagnostic) and all(r['within_tolerance'] for r in sensitivity) else 'DIFFERENCES_REQUIRE_REVIEW'
    write(DEST/'published_comparison.json',dict(status=status,relative_tolerance=1e-6,absolute_tolerance=1e-11,csv=checks,sensitivity=sensitivity,diagnostic=diagnostic,comparison_only=True,reference_outputs_used_as_training_inputs=False,time=time.time()))
    print(status,flush=True)
    if status!='PASS_WITHIN_REPORTED_TOLERANCE':raise SystemExit(2)

if __name__=='__main__':main()
