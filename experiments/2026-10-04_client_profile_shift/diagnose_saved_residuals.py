"""AB/AC common-service residual description; saved predictions/receipts only."""
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from statistics import median

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
STAGES={'AB':ROOT/'experiments/2026-10-04_fresh_session_replication','AC':HERE}
SERVICES=['youtube','instagram']
ARMS=['A_original','U']


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def summary(values):return dict(n=len(values),minimum=min(values),median=median(values),maximum=max(values)) if values else dict(n=0)


def count(rows,arm):
    return dict(n=len(rows),raw_correct=sum(r['models'][arm]['argmax_index']==r['y'] for r in rows),
        raw_wrong=sum(r['models'][arm]['argmax_index']!=r['y'] for r in rows),
        correct_accept=sum(r['models'][arm]['prediction_index']==r['y'] for r in rows),
        correct_argmax_rejected=sum(r['models'][arm]['argmax_index']==r['y'] and not r['models'][arm]['accepted'] for r in rows),
        wrong_accept=sum(r['models'][arm]['accepted'] and r['models'][arm]['prediction_index']!=r['y'] for r in rows),
        known_reject=sum(not r['models'][arm]['accepted'] for r in rows))


def features(row):
    ts,sizes,directions=(row[key] for key in ['times_us','sizes','directions'])
    assert len(ts)==len(sizes)==len(directions)==row['prefix_packets']
    return dict(capture_id=row['capture_id'],service=row['service'],profile=row.get('client_profile','AB_default_desktop'),
        packets=len(ts),span_ms=(ts[-1]-ts[0])/1000,registered_raw_wait_ms=row['raw_wait_ms'],
        client_packets=directions.count(1),server_packets=directions.count(-1),
        client_bytes=sum(s for s,d in zip(sizes,directions) if d==1),server_bytes=sum(s for s,d in zip(sizes,directions) if d==-1),
        direction_switches=sum(a!=b for a,b in zip(directions,directions[1:])),
        large_packets_ge1200=sum(s>=1200 for s in sizes),largest_gap_ms=max(b-a for a,b in zip(ts,ts[1:]))/1000,
        trigger=row['trigger'],input_sha256=row['input_sha256'],raw500_tensor_sha256=row['raw500_tensor_sha256'],
        normalized_input_sha256=row['normalized_input_sha256'])


def main():
    output=HERE/'residual_diagnosis.json';assert not output.exists()
    sources={};data={};admissions={};designs={};plans={}
    def pin(path):sources[str(path.relative_to(ROOT))]=sha(path);return path
    for tag,folder in STAGES.items():
        data[tag]=json.loads(pin(folder/'readout.json').read_text())
        admissions[tag]=json.loads(pin(folder/'admission.json').read_text())
        designs[tag]=json.loads(pin(folder/'design.json').read_text())
        plans[tag]=json.loads(pin(folder/'evaluation_plan.json').read_text())
        assert sha(folder/'admission.json')==data[tag]['admission_sha256']
        assert sha(pin(ROOT/admissions[tag]['inputs_path']))==admissions[tag]['inputs_sha256']
        assert all(v['batch']==1 and v['source_inputs_sha256']==admissions[tag]['inputs_sha256'] for v in data[tag]['inference'])
    pin(Path(__file__))
    helpers={p:h for p,h in data['AB']['sources_sha256'].items() if p.endswith(('/runner.py','/run_deadline_latency_budget.py','/run_deadline_score_probe.py','/prepare_cloud_preflight.py','/replay.py'))}
    for path,h in helpers.items():assert h==data['AC']['sources_sha256'][path]==sha(pin(ROOT/path))
    scope=dict(registered_utc=datetime.now(timezone.utc).isoformat(),sources_sha256=sources,
        method='Saved A/U predictions, common YouTube/Instagram fullpage service strata; AB default desktop vs AC explicit desktop/mobile separately. No across-stage session pairing.',
        input_description='First30 packet receipt features only; counts/time/bytes/direction summaries, no transformations or model calls.',
        paired_scope='Only AC complete Instagram pairs; missing mobile YouTube remains missing.',
        source_integrity='Readout/admission/input-file hashes and same-seed model identity/gate/runtime/helper hashes; no weight loading.',
        inference='Descriptive posthoc comparison, no causal attribution, no statistical significance or routing claim.')
    print(json.dumps(dict(registered_scope_sha256=digest(scope),sources_sha256=sources)),flush=True)
    identity={};results={};prefix_rows=[];row_results=[]
    assert data['AB']['class_order']==data['AC']['class_order']
    assert plans['AB']['runtime']==plans['AC']['runtime']
    for seed in ['42','43','44']:
        ab,ac=(data[tag]['seeds'][seed] for tag in ['AB','AC'])
        assert ab['operating_point']==ac['operating_point']
        identity[seed]=dict(policy_exact=True,operating_point=ac['operating_point'],models={})
        for arm in ARMS:
            assert ab['model_identity'][arm]==ac['model_identity'][arm]
            assert ac['model_identity'][arm]['weights_and_buffers_unchanged']
            identity[seed]['models'][arm]=dict(exact_identity=True,state_sha256=ac['model_identity'][arm]['state_sha256'],
                candidate=ac['model_identity'][arm]['candidate'])
        results[seed]={}
        for tag,sd in [('AB',ab),('AC',ac)]:
            common=[r for r in sd['rows'] if r['service'] in SERVICES and r['mode']=='fullpage']
            gate=sd['operating_point']['accept_threshold']
            adm={r['id']:r for r in admissions[tag]['rows']}
            for row in common:
                assert row['split']=='development' and row['y']>=0
                for key in ['input_sha256','raw500_tensor_sha256','normalized_input_sha256','times_us','sizes','directions','crop_contract']:
                    assert row[key]==adm[row['id']][key]
                assert {k:v for k,v in row.items() if k!='models'}=={k:v for k,v in next(r for r in data[tag]['seeds']['42']['rows'] if r['id']==row['id']).items() if k!='models'}
                row_results.append(dict(stage=tag,seed=int(seed),capture_id=row['capture_id'],service=row['service'],profile=row.get('client_profile','AB_default_desktop'),
                    y=row['y'],models={arm:dict(row['models'][arm],score_minus_gate=row['models'][arm]['entropy_score']-gate) for arm in ARMS}))
            groups={'common_fullpage_all':common,'all_known_context_only':[r for r in sd['rows'] if r['known']]}
            for service in SERVICES:
                groups[service]=[r for r in common if r['service']==service]
            for profile in ['AB_default_desktop'] if tag=='AB' else ['desktop','mobile_emulation']:
                groups[profile]=[r for r in common if r.get('client_profile','AB_default_desktop')==profile]
                for service in SERVICES:groups[service+'/'+profile]=[r for r in groups[profile] if r['service']==service]
            results[seed][tag]={g:{arm:count(rows,arm) for arm in ARMS} for g,rows in groups.items()}
            if seed=='42':prefix_rows.extend(dict(stage=tag,**features(r)) for r in common)
    prefix_groups={}
    keys=['packets','span_ms','client_packets','server_packets','client_bytes','server_bytes','direction_switches','large_packets_ge1200','largest_gap_ms']
    for tag in STAGES:
        for service in SERVICES:
            for profile in ['AB_default_desktop'] if tag=='AB' else ['desktop','mobile_emulation']:
                selected=[r for r in prefix_rows if r['stage']==tag and r['service']==service and r['profile']==profile]
                prefix_groups[tag+'/'+service+'/'+profile]={key:summary([r[key] for r in selected]) for key in keys}
    contracts={r['crop_contract'] for tag in STAGES for r in data[tag]['seeds']['42']['rows']}
    assert len(contracts)==1
    ac44={r['capture_id']:r for r in data['AC']['seeds']['44']['rows'] if r['known']}
    cross_seed=[]
    for cid,row in ac44.items():
        if row['models']['U']['argmax_index']==row['y']:continue
        other=[next(r for r in data['AC']['seeds'][s]['rows'] if r['capture_id']==cid) for s in ['42','43']]
        cross_seed.append(dict(capture_id=cid,seed44_argmax=row['models']['U']['argmax'],both_other_seeds_raw_correct=all(r['models']['U']['argmax_index']==r['y'] for r in other)))
    paired={s:[p for p in data['AC']['seeds'][s]['client_profile_pairs']['pairs'] if p['known']] for s in results}
    out=dict(status='AB_AC_saved_residual_diagnosis_complete',completed_utc=datetime.now(timezone.utc).isoformat(),
        scope_registration=scope,scope_sha256=digest(scope),sources_sha256=sources,
        parity=dict(per_seed=identity,runtime=plans['AC']['runtime'],runtime_exact=True,shared_helpers_sha256=helpers,crop_contract=next(iter(contracts)),
            receipt_to_readout_input_identity_exact=True,input_metadata_identical_across_seeds=True,
            desktop_across_stages_not_identical=designs['AC']['profile_derivation']['desktop_platform']),
        counts=results,rows=row_results,prefix_rows=prefix_rows,prefix_group_descriptions=prefix_groups,
        AC_known_profile_pairs=paired,AC_seed44_raw_errors_cross_seed=cross_seed,
        missing=admissions['AC']['missing_or_failed_sessions'],novelty_excluded=admissions['AC']['novelty']['novelty_excluded'],
        interpretation=[
            'Do not compare AB all-known20/24 directly with AC1/9: service and loading-mode composition differ. Match YouTube/Instagram fullpage strata first.',
            'AB44 common fullpage already had CA1/4(raw3/4); AC44 desktop CA1/6(raw2/6), mobile Instagram CA0/3(raw0/3). This is not an exclusively mobile failure.',
            'All common admitted prefixes contain30 packets before500ms; sparse/truncated prefix length does not explain this contrast. Time/size/direction variation remains descriptive.',
            'AB default desktop and AC explicit desktop are separate fresh sessions and differently specified profiles; packet differences cannot isolate time, server response, session variation or profile causes.',
            'The same AC inputs are raw-correct under U42/43 but seven are raw-wrong under U44. This shows seed-dependent decision behavior, not a proved training or representation cause.',
            'Complete known profile pairs are Instagram only. Mobile YouTube technical exclusions are neither model errors nor successes.',
            'Original source outside failures remain; no router, checkpoint selection, gate tuning or new model evaluation is justified by these descriptive counts alone.'
        ],new_model_forwards=0,new_fits=0,new_calibrations=0,new_captures=0,gate_tuning=False,final_test_opened=False,policy_adopted=False)
    assert all(sha(ROOT/p)==h for p,h in sources.items())
    output.write_text(json.dumps(out,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps(dict(path=str(output.relative_to(ROOT)),sha256=sha(output),seed44=results['44'],prefix_groups=prefix_groups),indent=2))


if __name__=='__main__':main()
