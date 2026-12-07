"""Export captured packets, verify main-flow evidence, then run frozen policies."""
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent/'2026-10-03_input_contract'),str(HERE.parent/'2026-10-03_browser_probe')]
import replay as r
from netlog_evidence import evidence


def main():
    plan=r.READ(HERE/'plan.json');manifest=r.READ(HERE/'captures/manifest.json')
    assert manifest['status']=='capture_complete'
    assert manifest['plan_sha256']==r.sha256(HERE/'plan.json')
    assert manifest['controller_sha256']==r.sha256(HERE/'controller.cjs')
    protocol=r.READ(r.HERE/'frozen_protocol.json')
    assert r.sha256(r.HERE/'frozen_protocol.json')==plan['model_protocol_sha256']
    models={};ref=protocol['seeds']['42']
    for name,info in ref['models'].items():
        run=r.ROOT/info['run_dir'];assert r.sha256(run/'best.pt')==info['checkpoint_sha256']
        models[name],_,_=r.g.load_run(run.parents[2],run);models[name].requires_grad_(False)
    image=subprocess.check_output(['docker','image','inspect','quic-capstone-ipfixprobe:5.8.0',
                                   '--format','{{.Id}}'],text=True).strip()
    assert image=='sha256:a012230fb6d6eea2fb75dd80884bcacc5a451ccbe7b57ea2676a3b76a89931fe'
    rows=[];exports=[];sources=[Path(__file__),HERE/'plan.json',HERE/'controller.cjs',HERE/'captures/manifest.json',
                              r.HERE/'frozen_protocol.json',HERE.parent/'2026-10-03_browser_probe/netlog_evidence.py']
    for case in manifest['runs']:
        folder=HERE/'captures'/case['folder'];url=plan['urls'][case['service']]
        for f in ['capture.pcap','client.json','netlog.json']:
            assert r.sha256(folder/f)==case['files_sha256'][f]
            sources.append(folder/f)
        command=['docker','run','--rm','--network','none','--cap-drop','ALL','--read-only','--tmpfs','/tmp',
            '--mount',f'type=bind,src={folder/"capture.pcap"},dst=/input.pcap,readonly',
            '--mount',f'type=bind,src={folder},dst=/output',image,
            '-i','pcap;file=/input.pcap','-s','cache;active=300;inactive=30',
            '-p','pstats','-p','quic','-o','text;file=/output/exporter.txt;mac']
        exported=subprocess.run(command,capture_output=True,text=True,timeout=45)
        (folder/'exporter.log').write_text(exported.stdout+exported.stderr)
        assert exported.returncode==0
        sources.append(folder/'exporter.txt')
        exports.append(dict(folder=folder.name,command=command,image_id=image,
            pcap_sha256=r.sha256(folder/'capture.pcap'),export_sha256=r.sha256(folder/'exporter.txt')))
        proof=evidence(folder/'netlog.json',url);client=r.READ(folder/'client.json')
        observed=[x for x in client['requests'] if x['phase']=='observation']
        policy_pass=client['status']=='complete' and not client['errors'] and all(x['acknowledged'] for x in observed)
        if case['condition']=='document_only':
            policy_pass=policy_pass and all(x['action']==('continue' if x['root_frame'] and x['resource_type']=='Document' else 'block') for x in observed)
        else:
            policy_pass=policy_pass and all(x['action']=='continue' for x in observed)
        row=dict(service=case['service'],condition=case['condition'],folder=case['folder'],attempt=case['attempt'],
            capture_quality_pass=case['capture_quality_pass'],capture_counts=case['counts'],
            controller_policy_pass=policy_pass,resource_counts=client['counts'],resource_count_scope=client['resource_count_scope'],
            observed_ms=client['observed_ms'],main_responses=client['main_responses'],protocol_evidence=proof)
        rows.append(row)
        if not case['capture_quality_pass'] or not proof['admitted'] or not policy_pass or case['client_exit']!=0:
            row.update(status='excluded',reason='capture_or_protocol_or_control_evidence_failed');continue
        assert proof['server_ip']==manifest['pinned_ipv4'][case['service']]
        target={(proof['client_ip'],proof['client_port']),(proof['server_ip'],proof['server_port'])}
        records=r.parse_export((folder/'exporter.txt').read_text())
        selected=[x for x in records if {(x['src_ip'],x['src_port']),(x['dst_ip'],x['dst_port'])}==target]
        assert len(selected)==1,'Ambiguous exporter tuple'
        original=selected[0]
        events=[e for e in r.packet_events(folder/'capture.pcap') if {e[1],e[2]}==target and e[3]>0]
        prefix=events[:30]
        assert [e[0] for e in prefix]==original['times_us']
        assert [e[3] for e in prefix]==original['sizes']
        assert [1 if e[1]==(original['src_ip'],original['src_port']) else -1 for e in prefix]==original['directions']
        replayed,=r.replay_events(prefix)
        x=r.to_ppi(replayed,{proof['client_ip']},deadline_ms=500)
        np.testing.assert_array_equal(x,r.to_ppi(original,{proof['client_ip']},deadline_ms=500))
        np.save(folder/'frozen_500ms.npy',x)
        policies={}
        for role in ['original','temporal','cascade','q30']:
            c=ref['temporal_calibration'] if role=='temporal' else ref['calibration']
            primary=models['temporal' if role=='temporal' else 'original']
            secondary=models['temporal'] if role in ['cascade','q30'] else None
            pred,score,accepted,_,handoff=r.predict(primary,secondary,torch.from_numpy(r.runner.clip(x[None])),
                c['temperature'],c['accept_threshold'],c['handoff_threshold'] if role=='q30' else None)
            policies[role]=dict(prediction='REJECT' if pred[0]<0 else protocol['class_order'][int(pred[0])],
                entropy_score=float(score[0]),accepted=bool(accepted[0]),handoff=bool(handoff[0]))
        assert policies['original']['accepted']==policies['cascade']['accepted']==policies['q30']['accepted']
        row.update(status='diagnostic_complete',policies=policies,original_gate=ref['calibration']['accept_threshold'],
            raw_wait_ms=(replayed['ready_us']-replayed['times_us'][0])/1000,trigger=replayed['trigger'],
            prefix_packets=int(np.count_nonzero(x[1])),raw_ppi=x.tolist(),
            other_exported_flows=len(records)-1,main_connection_request_count=proof['session_request_header_count'],
            exporter_quic_version=original['quic_version'],exporter_sni=original['sni'],native_exporter_prefix_exact=True,
            post_prefix_timestamp_reversals=[dict(packet_index=i,delta_us=events[i][0]-events[i-1][0],
                elapsed_ms=(events[i][0]-events[0][0])/1000) for i in range(30,len(events)) if events[i][0]<events[i-1][0]])
        print(folder.name,row['prefix_packets'],round(row['raw_wait_ms'],3),
              {k:(p['prediction'],round(p['entropy_score'],4)) for k,p in policies.items()},flush=True)
    pairs=[]
    for service in plan['services']:
        pair=[x for x in rows if x['service']==service and x['status']=='diagnostic_complete']
        by_condition={x['condition']:x for x in pair}
        assert len(by_condition)==len(pair),'Multiple admitted runs for one condition'
        if set(by_condition)!=set(plan['conditions']):
            pairs.append(dict(service=service,paired=False));continue
        a,b=[by_condition[k] for k in ['document_only','fullpage']]
        xa,xb=np.array(a['raw_ppi']),np.array(b['raw_ppi'])
        pairs.append(dict(service=service,paired=True,document_only_score=a['policies']['q30']['entropy_score'],
            fullpage_score=b['policies']['q30']['entropy_score'],document_only_prediction=a['policies']['q30']['prediction'],
            fullpage_prediction=b['policies']['q30']['prediction'],
            changed_slots=int(np.count_nonzero(np.any(xa!=xb,axis=0))),
            changed_slots_by_channel={n:int(np.count_nonzero(xa[i]!=xb[i])) for i,n in enumerate(['IPT','DIR','SIZE'])},
            fixed_peer_ip=manifest['pinned_ipv4'][service]))
    r.runner.atomic_json(HERE/'captures/exports.json',dict(rows=exports))
    r.runner.atomic_json(HERE/'readout.json',dict(status='diagnostic_complete',rows=rows,pairs=pairs,new_fits=0,
        accuracy_evaluated=False,source_sha256={str(p.relative_to(r.ROOT)):r.sha256(p) for p in sources},
        limitations=['One public homepage session per condition/service on the same Docker network; not actual app-use accuracy.',
            'Both conditions use the same root-page CDP interception. Resource counts cover observed attached-page events, not every browser process.',
            'Native first30 prefix and raw500ms cropping checked; full-flow metadata/NetLog are retrospective admission evidence, not a live500ms SLA.',
            'Missing exporter QUIC metadata is recorded separately from independently verified HTTP3 success.',
            'Models and gates remain fixed; these are development diagnostics, not an independent final model-selection test.']))


if __name__=='__main__':
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    with torch.inference_mode(),torch.backends.nnpack.flags(enabled=False):main()
