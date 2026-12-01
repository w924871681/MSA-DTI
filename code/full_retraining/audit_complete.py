"""Check joint coverage and sealed-file identity after the full fresh computation."""
from common import *


def main():
    checked=[];counts={}
    def verify(path,digest=None):
        path=Path(path).resolve();assert path.is_relative_to(OUT.resolve()) or path.is_relative_to(NATIVE.resolve())
        actual=file_hash(path)
        if digest is not None:assert actual==digest,('file changed after seal',str(path))
        checked.append(dict(path=path.relative_to(PACKAGE).as_posix(),sha256=actual))
        return path
    source=read(OUT/'source_training/complete.json');assert source['status']=='PASS' and len(source['rows'])==132
    for row in source['rows']:verify(PACKAGE/row['path'],row['sha256'])
    counts['fresh_source_models']=132
    sampling_hash=file_hash(CODE/'protocol/representative_inputs.json')
    screen=read(OUT/'screening/comparison.json');assert screen['reference_match'] and screen['bank_match']
    for stage in ('A','B'):
        entries=[OUT/'screening'/stage/c['slug']/'complete.json' for c in cases(stage)]
        assert len(entries)==80
        for path in entries:
            meta=read(verify(path));verify(path.parent/'validation_seal.json',meta['validation_seal_sha256'])
            verify(path.parent/'predictions.npz',meta['predictions_sha256'])
        counts['screening_'+stage+'_tasks']=len(entries)
    for stage in ('C','D','E','azure','ufcg'):
        entries=[OUT/'responses'/stage/c['slug']/'complete.json' for c in cases(stage)]
        for path in entries:
            meta=read(verify(path));assert meta['target_future_read'] is False and len(meta['records'])==19
            assert meta['sampling_protocol_sha256']==sampling_hash
            assert meta['development_outcomes_read']==(stage in ('C','D'))
            seal=read(verify(path.parent/'prefix_seal.json',meta['prefix_seal_sha256']))
            assert seal['future_read'] is False
            verify(path.parent/'prefix_features.npz',seal['features_sha256'])
            for row in meta['records']:
                verify(source_path(meta['case']['H'],row['arch']),row['source_sha256'])
                verify(path.parent/f"A{row['arch']}_U50.pt",row['state_sha256'])
        counts['response_'+stage+'_tasks']=len(entries)
    assert sum(counts['response_'+s+'_tasks'] for s in ('C','D','E','azure','ufcg'))==448
    cal=OUT/'calibration/outputs'
    for shard in range(4):
        fits=list((cal/'fits'/f'sh{shard}').glob('*.json'));assert len(fits)==211
        for path in fits:
            meta=read(verify(path));verify(path.with_suffix('.npz'),meta['arrays']['sha256'])
        seal=read(verify(cal/f'sealed_{shard}.json'));assert seal['target_quality_read'] is False and seal['status']=='SEALED'
        for key in ('scores','details'):verify(cal/f'{key}_{shard}.json',seal[key]['sha256'])
    counts['nested_calibration_fits']=844
    nas=OUT/'baselines/nas/outputs'
    for kind in ('hmeta','tnas'):
        for h in (1,4):
            trace=read(nas/'training'/f'{kind}_H{h}.json')['trace'];assert trace[-1]['step']==400
            for suffix in ('','_step100','_step200','_step400'):verify(nas/'source_models'/f'{kind}_H{h}{suffix}.pt')
    choices=read(nas/'nas_selections.json');assert len(choices)==1440
    wanted={(r['H'],r['arch']) for r in choices}
    for h,i in sorted(wanted):
        path=nas/'final_source'/f'H{h}_A{i}.pt';meta=read(path.with_suffix('.json'));assert meta['steps']==400
        verify(path,meta['sha256'])
    counts.update(nas_meta_jobs=4,nas_decisions=1440,nas_decoded_source_models=len(wanted))
    import ptft,ra,pave
    assert read(ptft.PTOUT/'selection.json')['match']
    counts['ptft_C_tasks']=len(list((ptft.PTOUT/'selection').glob('*/complete.json')));assert counts['ptft_C_tasks']==80
    trained=read(ra.OUT/'training_complete.json');assert len(trained)==4
    for name,row in trained.items():verify(ra.OUT/'checkpoints'/(name+'.pt'),row['sha256'])
    for h in (1,4):verify(pave.O/f'pave_source_H{h}.pt')
    counts.update(reuse_aware_encoders=4,pave_source_probes=2)
    for root,stages,expected in [(OUT/'evaluation',('E','azure','ufcg'),288),(OUT/'baseline_evaluation',('E','azure'),240)]:
        seal=read(verify(root/'all_prefix_sealed.json'));assert seal['status']=='SEALED' and seal['future_read'] is False
        entries=seal.get('targets',seal.get('rows'));assert len(entries)==expected
        for row in entries:
            folder=root/row['stage']/row['slug'];meta=read(verify(folder/'prefix_complete.json',row['sha256']));assert meta['future_read'] is False
            future=read(verify(folder/'future_complete.json'));verify(folder/'predictions.npz',future['predictions_sha256'])
        counts[root.name+'_tasks']=expected
    for kind in ('B','A1','A2_A3_A4'):
        root=OUT/'diagnostics'/kind;seal=read(verify(root/'global_seal.json'));assert len(seal['rows'])==120 and seal['future_read'] is False
        for row in seal['rows']:
            folder=root/row['slug'];verify(folder/'prefix_complete.json',row['sha256'])
            meta=read(verify(folder/'future_complete.json'));verify(folder/'predictions.npz',meta['predictions_sha256'])
        counts['diagnostic_'+kind+'_tasks']=120
    routing=read(verify(OUT/'routing/summary.json'));assert routing['status']=='PASS' and routing['original_counts_match']
    assert read(verify(OUT/'routing/ufcg_reload.json'))['status']=='PASS'
    counts.update(routing_geometry_states=routing['geometry_states'],routing_deployed_instances=routing['deployed_instances'])
    timing=read(verify(OUT/'timing/summary118.json'));assert timing['all_topologies_identical'] and timing['n_cases']==12
    latency=read(verify(OUT/'latency/complete.json'));assert latency['rows']==76
    comparison=read(verify(OUT/'comparison/published_comparison.json'))
    numerical_pass=comparison['status']=='PASS_WITHIN_REPORTED_TOLERANCE'
    pdfs=read(verify(OUT/'figures/pdf_properties.json'));assert len(pdfs['figures'])==7
    for row in pdfs['figures']:verify(OUT/'figures'/row['file'],row['sha256'])
    counts.update(timing_cases=12,latency_architecture_device_cases=76,regenerated_experimental_pdfs=7)
    # Record computational coverage even when the separate strict numerical
    # comparison fails. Such a report is explicitly not an overall PASS, and
    # this command retains its nonzero failure exit status below.
    status='PASS_REQUIRES_VISUAL_AND_PUBLICATION_REVIEW' if numerical_pass else 'COVERAGE_COMPLETE_NUMERICAL_DIFFERENCES_REMAIN'
    write(OUT/'complete_run_audit.json',dict(status=status,time=time.time(),counts=counts,
        numerical_comparison_status=comparison['status'],strict_numerical_comparison_pass=numerical_pass,
        checked_files=checked,raw_bitbrains_sha256=file_hash(RAW),
        scope='Fresh training and evaluation for the current paper using original Bitbrains input and frozen Azure/UFCG carriers.',
        provider_raw_azure_ufcg_ingestion_rerun=False,static_method_artwork_recreated=False,
        frozen_reference_results_used_only_for_comparison=True,hardware_timings_claimed_identical=False,
        fixed_sampling_inputs_reused=True,sampling_protocol_sha256=sampling_hash,
        cross_platform_reclustering_claimed_identical=False))
    print(status,counts,flush=True)
    if not numerical_pass:raise SystemExit(2)


if __name__=='__main__':main()
