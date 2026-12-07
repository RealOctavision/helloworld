"""Frozen model comparison only after exact HTTP/3 connection attribution."""
import json
from pathlib import Path
import sys
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'2026-10-03_input_contract'))
import replay as r
from netlog_evidence import evidence


def endpoints(record):
    return {(record['src_ip'],record['src_port']), (record['dst_ip'],record['dst_port'])}


def main():
    plan=r.READ(HERE/'plan.json'); manifest=r.READ(HERE/'captures/manifest.json')
    protocol=r.READ(r.HERE/'frozen_protocol.json')
    assert r.sha256(r.HERE/'frozen_protocol.json')==plan['frozen_protocol_sha256']
    assert manifest['plan_sha256']==r.sha256(HERE/'plan.json')
    models={}; ref=protocol['seeds']['42']
    for name, info in ref['models'].items():
        run=r.ROOT/info['run_dir'];assert r.sha256(run/'best.pt')==info['checkpoint_sha256']
        models[name], _, _=r.g.load_run(run.parents[2],run);models[name].requires_grad_(False)
    cases=[dict(row,folder=row['service']+'_'+row['client']) for row in manifest['runs']]
    retry=r.READ(HERE/'captures/youtube_chromium_fullpage_retry64/retry_result.json')
    cases.append(dict(retry,service='youtube',client='chromium_fullpage',folder='youtube_chromium_fullpage_retry64'))
    rows=[];sources=[Path(__file__),HERE/'netlog_evidence.py',HERE/'plan.json',HERE/'captures/manifest.json',
        HERE/'captures/exports.json',HERE/'captures/youtube_chromium_fullpage_retry64/retry_result.json',r.HERE/'frozen_protocol.json']
    export_refs={x['capture']:x for x in r.READ(HERE/'captures/exports.json')['rows']}
    for case in cases:
        folder=HERE/'captures'/case['folder'];url=plan['urls'][case['service']]
        row=dict(service=case['service'],client=case['client'],folder=case['folder'],
                 capture_quality_pass=case['capture_quality_pass'],capture_counts=case['counts'])
        rows.append(row)
        assert r.sha256(folder/'capture.pcap')==case['files_sha256']['capture.pcap']
        for key,file in [('pcap_sha256','capture.pcap'),('export_sha256','exporter.txt')]:
            assert r.sha256(folder/file)==export_refs[case['folder']][key]
        sources.extend([folder/'capture.pcap',folder/'exporter.txt'])
        records=r.parse_export((folder/'exporter.txt').read_text())
        if case['client']=='curl':
            client=r.READ(folder/'client.json');sources.append(folder/'client.json')
            selected=[x for x in records if r.confirmed_client_host(x,client)]
            proof=dict(admitted=len(selected)==1 and 200<=int(client['http_code'])<300,
                       http_status=client.get('http_code'),http_version=client.get('http_version'),
                       client_ip=client.get('local_ip'),client_port=client.get('local_port'),
                       server_ip=client.get('remote_ip'),server_port=client.get('remote_port'),
                       host=client.get('url.host'))
        else:
            proof=evidence(folder/'netlog.json',url);sources.append(folder/'netlog.json')
        row['protocol_evidence']=proof
        if not case['capture_quality_pass'] or not proof['admitted'] or case['client_exit']!=0:
            row.update(status='excluded',reason='capture_loss_or_protocol_or_client_failure')
            continue
        assert proof['server_ip']==manifest['pinned_ipv4'][case['service']]
        target={(proof['client_ip'],proof['client_port']),(proof['server_ip'],proof['server_port'])}
        selected=[x for x in records if endpoints(x)==target]
        assert len(selected)==1, 'Ambiguous exporter tuple'
        original=selected[0]
        events=r.packet_events(folder/'capture.pcap')
        target_events=[event for event in events if {event[1],event[2]}==target and event[3]>0]
        # Stop at the information actually available to the classifier. A later
        # capture timestamp reversal cannot retroactively change a 30-packet decision.
        prefix=target_events[:30]
        replayed,=r.replay_events(prefix)
        assert [e[0] for e in prefix]==original['times_us']
        assert [e[3] for e in prefix]==original['sizes']
        expected_dirs=[1 if e[1]==(original['src_ip'],original['src_port']) else -1 for e in prefix]
        assert expected_dirs==original['directions']
        x=r.to_ppi(replayed,{proof['client_ip']},deadline_ms=500)
        np.testing.assert_array_equal(x,r.to_ppi(original,{proof['client_ip']},deadline_ms=500))
        np.save(folder/'frozen_500ms.npy',x)
        policies={}
        for role in ['original','temporal','cascade','q30']:
            c=ref['temporal_calibration'] if role=='temporal' else ref['calibration']
            primary=models['temporal' if role=='temporal' else 'original']
            secondary=models['temporal'] if role in ['cascade','q30'] else None
            upper=c['handoff_threshold'] if role=='q30' else None
            pred,score,accepted,_,handoff=r.predict(primary,secondary,torch.from_numpy(r.runner.clip(x[None])),c['temperature'],c['accept_threshold'],upper)
            policies[role]=dict(prediction='REJECT' if pred[0]<0 else protocol['class_order'][int(pred[0])],
                entropy_score=float(score[0]),accepted=bool(accepted[0]),handoff=bool(handoff[0]))
        assert policies['original']['accepted']==policies['q30']['accepted']==policies['cascade']['accepted']
        reversals=[dict(packet_index=i,delta_us=target_events[i][0]-target_events[i-1][0],
                        elapsed_ms=(target_events[i][0]-target_events[0][0])/1000)
                   for i in range(1,len(target_events)) if target_events[i][0]<target_events[i-1][0]]
        row.update(status='diagnostic_complete',policies=policies,
            original_gate=ref['calibration']['accept_threshold'],raw_wait_ms=(replayed['ready_us']-replayed['times_us'][0])/1000,
            prefix_packets=int(np.count_nonzero(x[1])),raw_ppi=x.tolist(),
            other_exported_flows=len(records)-1,post_prefix_timestamp_reversals=reversals,
            exporter_quic_version=original['quic_version'],exporter_parsed_clienthello=original['quic_parsed_ch'],
            exporter_sni=original['sni'],native_exporter_prefix_exact=True,
            category_candidates=r.domain_candidates(proof.get('host') or proof['session_hosts'][0]))
        print(case['folder'], row['prefix_packets'],round(row['raw_wait_ms'],3),
              {k:(v['prediction'],round(v['entropy_score'],4)) for k,v in policies.items()},flush=True)
    pairs=[]
    for service in plan['services']:
        pair=[x for x in rows if x['service']==service and x['status']=='diagnostic_complete']
        assert len(pair)==2 and {x['client'] for x in pair}==set(plan['clients'])
        a=next(x for x in pair if x['client']=='curl');b=next(x for x in pair if x['client']=='chromium_fullpage')
        pairs.append(dict(service=service,curl_score=a['policies']['q30']['entropy_score'],
            browser_score=b['policies']['q30']['entropy_score'],curl_prediction=a['policies']['q30']['prediction'],
            browser_prediction=b['policies']['q30']['prediction'],fixed_peer_ip=manifest['pinned_ipv4'][service]))
    r.runner.atomic_json(HERE/'readout.json',dict(status='diagnostic_complete',rows=rows,pairs=pairs,new_fits=0,
        accuracy_evaluated=False,source_sha256={str(p.relative_to(r.ROOT)):r.sha256(p) for p in sources},
        limitations=['Three service pairs, one session each; fresh profiles on same MacDocker network, no app-accuracy claim.',
            'Curl versus fullpage Chromium changes stack, request headers and page loading together; not a pure transport-stack effect.',
            'Protocol and tuple are verified independently of exporter QUIC extension; that extension is absent for Chromium main flows.',
            'OriginalYouTube browser kernel-loss capture excluded; only before-inference quality retry64 admitted.',
            'First30 payload ordering checked directly; 5us YouTube curl timestamp reversal atpacket924 afterdecision preserved without sorting.',
            'Nested Chromium sandbox unavailable; disposable read-only Docker/defaultseccomp/no-new-privileges remain, browser process drops all capabilities.']))


if __name__=='__main__':
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    with torch.inference_mode(),torch.backends.nnpack.flags(enabled=False):main()
