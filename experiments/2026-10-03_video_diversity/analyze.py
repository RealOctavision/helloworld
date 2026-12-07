"""Frozen connection-level readout of four preregistered content-diversity sessions."""
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import json
import subprocess
import sys
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent/'2026-10-03_video_probe'),str(HERE.parent/'2026-10-03_input_contract'),str(HERE.parent/'2026-10-03_browser_probe')]
import replay as r
from netlog_evidence import evidence as main_evidence
from media_evidence import evidence as media_evidence
POLICIES=['original','temporal','cascade','q30']
EXPERIMENTS=['2026-10-03_video_diversity']


def playback(client,video_id):
    samples=client['playback_samples'];spans=[];current=[]
    for s in samples:
        valid=(s.get('player_video_id')==video_id and not s.get('ad_showing')
            and s.get('ready_state',0)>=2 and s.get('video_width',0)>0
            and s.get('paused') is False and s.get('ended') is False
            and s.get('video_error') is None and s.get('player_state')==1)
        if valid and current and s['current_time']<current[-1]['current_time']:
            spans.append(current);current=[]
        if valid:current.append(s)
        elif current:spans.append(current);current=[]
    if current:spans.append(current)
    best=max(spans,key=lambda ss:ss[-1]['current_time']-ss[0]['current_time'],default=[])
    advance=best[-1]['current_time']-best[0]['current_time'] if len(best)>=2 else 0
    media=[x for x in client['network_responses'] if x['host'].endswith('.googlevideo.com')
           and x['path']=='/videoplayback' and 200<=x['status']<300 and x['data_length']>0]
    return dict(admitted=advance>=3 and bool(media),requested_video_id=video_id,
        samples=len(samples),valid_contiguous_samples=len(best),longest_contiguous_advance_seconds=advance,
        max_target_current_time=max((s['current_time'] or 0 for s in samples if s.get('player_video_id')==video_id),default=0),
        max_decoded_frames=max((s['decoded_frames'] or 0 for s in samples),default=0),
        any_ad_showing=any(s['ad_showing'] for s in samples),
        play_errors=sorted({s['play_error'] for s in samples if s.get('play_error')}),
        sampling_errors=client['playback_sampling_errors'],play_actions=client.get('play_actions',[]),
        successful_media_response_count=len(media),media_data_bytes=sum(s['data_length'] for s in media),
        media_protocol_counts=dict(Counter(s['protocol'] for s in media)),
        first_valid_sample_ms=best[0]['elapsed_ms'] if best else None,
        reason='target_video_progress_and_media_received' if advance>=3 and media else 'target_playback_progress_not_verified')


def main():
    sources={Path(__file__),HERE.parent/'2026-10-03_video_probe/media_evidence.py',HERE.parent/'2026-10-03_browser_probe/netlog_evidence.py'}
    protocol_path=r.HERE/'frozen_protocol.json';protocol=r.READ(protocol_path);sources.add(protocol_path)
    def verify(path,expected):
        assert r.sha256(path)==expected,f'Changed source: {path}'
        sources.add(path)
    for module in [r.g,r.runner,__import__('benchmark_deadline_temporal_gate'),
                   __import__('run_deadline_score_probe'),__import__('teacher_lab'),r.runner.legacy]:
        p=Path(module.__file__);verify(p,protocol['sources'][str(p.relative_to(r.ROOT))]['sha256'])
    image=subprocess.check_output(['docker','image','inspect','quic-capstone-ipfixprobe:5.8.0','--format','{{.Id}}'],text=True).strip()
    assert image=='sha256:a012230fb6d6eea2fb75dd80884bcacc5a451ccbe7b57ea2676a3b76a89931fe'
    sessions=[];inputs=[];exports=[]
    for name in EXPERIMENTS:
        base=HERE.parent/name;plan=r.READ(base/'plan.json');manifest=r.READ(base/'captures/manifest.json')
        assert manifest['status']=='capture_complete'
        verify(base/'plan.json',manifest['plan_sha256']);verify(base/'controller.cjs',manifest['controller_sha256'])
        verify(base/'capture.py',manifest['capture_script_sha256']);verify(protocol_path,plan['model_protocol_sha256'])
        sources.add(base/'captures/manifest.json')
        for case in manifest['runs']:
            folder=base/'captures'/case['folder'];client=r.READ(folder/'client.json')
            for filename in ['capture.pcap','client.json','netlog.json']:
                verify(folder/filename,case['files_sha256'][filename])
            control=(case['client_exit']==0 and client['status']=='complete' and not client['errors']
                and all(x['acknowledged'] and x['action']=='continue' for x in client['requests'] if x['phase']=='observation'))
            mainproof=main_evidence(folder/'netlog.json',plan['urls'][case['service']])
            mediaproof=media_evidence(folder/'netlog.json',client)
            play=playback(client,plan['video_ids'][case['service']])
            session=dict(experiment=name,video_id=plan['video_ids'][case['service']],folder=folder.name,capture_quality_pass=case['capture_quality_pass'],
                counts=case['counts'],controller_pass=control,observed_ms=client['observed_ms'],
                playback=play,main_evidence=mainproof,media_evidence=mediaproof)
            sessions.append(session)
            if not control or not case['capture_quality_pass']:continue
            command=['docker','run','--rm','--network','none','--cap-drop','ALL','--read-only','--tmpfs','/tmp',
                '--mount',f'type=bind,src={folder/"capture.pcap"},dst=/input.pcap,readonly',
                '--mount',f'type=bind,src={folder},dst=/output',image,
                '-i','pcap;file=/input.pcap','-s','cache;active=300;inactive=30',
                '-p','pstats','-p','quic','-o','text;file=/output/exporter.txt;mac']
            exported=subprocess.run(command,capture_output=True,text=True,timeout=45)
            (folder/'exporter.log').write_text(exported.stdout+exported.stderr);assert exported.returncode==0
            sources.add(folder/'exporter.txt');exports.append(dict(experiment=name,folder=folder.name,
                command=command,image_id=image,pcap_sha256=r.sha256(folder/'capture.pcap'),
                export_sha256=r.sha256(folder/'exporter.txt')))
            records=r.parse_export((folder/'exporter.txt').read_text());events=r.packet_events(folder/'capture.pcap')
            candidates=[]
            if mainproof['admitted']:candidates.append(('main_document',mainproof))
            by_session={}
            for proof in mediaproof['rows']:
                if proof['admitted']:by_session.setdefault(proof['session_id'],proof)
            candidates.extend(('media_endpoint',p) for p in by_session.values())
            for role,proof in candidates:
                target={(proof['client_ip'],proof['client_port']),(proof['server_ip'],proof['server_port'])}
                selected=[x for x in records if {(x['src_ip'],x['src_port']),(x['dst_ip'],x['dst_port'])}==target]
                assert len(selected)==1,'Ambiguous exporter tuple'
                original=selected[0];flow=[e for e in events if {e[1],e[2]}==target and e[3]>0];prefix=flow[:30]
                assert [e[0] for e in prefix]==original['times_us']
                assert [e[3] for e in prefix]==original['sizes']
                assert [1 if e[1]==(original['src_ip'],original['src_port']) else -1 for e in prefix]==original['directions']
                replayed,=r.replay_events(prefix);x=r.to_ppi(replayed,{proof['client_ip']},deadline_ms=500)
                np.testing.assert_array_equal(x,r.to_ppi(original,{proof['client_ip']},deadline_ms=500))
                verified_host=proof['session_hosts'][0] if role=='main_document' else proof['host']
                expected,=r.domain_candidates(verified_host);assert expected=='youtube'
                path=folder/f"{role}_{proof['session_id']}_500ms.npy";np.save(path,x);sources.add(path)
                inputs.append(dict(experiment=name,video_id=plan['video_ids'][case['service']],folder=folder.name,role=role,session_id=proof['session_id'],
                    playback_verified=play['admitted'],host=verified_host,expected_endpoint_class=expected,
                    tuple={k:proof[k] for k in ['client_ip','client_port','server_ip','server_port']},
                    session_request_header_count=proof['session_request_header_count'],
                    raw_wait_ms=(replayed['ready_us']-replayed['times_us'][0])/1000,
                    prefix_packets=int(np.count_nonzero(x[1])),trigger=replayed['trigger'],
                    native_exporter_prefix_exact=True,exporter_quic_version=original['quic_version'],exporter_sni=original['sni'],
                    raw_ppi=x.tolist(),input_sha256=r.sha256(path),
                    post_prefix_timestamp_reversals=[dict(packet_index=i,delta_us=flow[i][0]-flow[i-1][0])
                        for i in range(30,len(flow)) if flow[i][0]<flow[i-1][0]],seeds={},x=x))
    model_verification={}
    for seed in ['42','43','44']:
        ref=protocol['seeds'][seed];models={};model_verification[seed]={}
        for role,info in ref['models'].items():
            for key in ['checkpoint_path','config_source','metrics_source','class_order_source']:
                relative=info[key];verify(r.ROOT/relative,protocol['sources'][relative]['sha256'])
            assert r.sha256(r.ROOT/info['checkpoint_path'])==info['checkpoint_sha256']
            assert r.READ(r.ROOT/info['class_order_source'])['classes']==protocol['class_order']
            run=r.ROOT/info['run_dir'];models[role],_,_=r.g.load_run(run.parents[2],run,'cpu');models[role].requires_grad_(False)
            assert r.runner.legacy.CLASSES==protocol['class_order']
            model_verification[seed][role]=dict(checkpoint_sha256=info['checkpoint_sha256'],class_order_exact=True)
        for item in inputs:
            policies={}
            for role in POLICIES:
                c=ref['temporal_calibration'] if role=='temporal' else ref['calibration']
                pred,score,accepted,_,handoff=r.predict(models['temporal' if role=='temporal' else 'original'],
                    models['temporal'] if role in ['cascade','q30'] else None,
                    torch.from_numpy(r.runner.clip(item['x'][None])),c['temperature'],c['accept_threshold'],
                    c['handoff_threshold'] if role=='q30' else None)
                p='REJECT' if pred[0]<0 else protocol['class_order'][int(pred[0])]
                policies[role]=dict(prediction=p,entropy_score=float(score[0]),accepted=bool(accepted[0]),handoff=bool(handoff[0]),
                    accept_threshold=c['accept_threshold'],endpoint_outcome='rejected' if not accepted[0] else
                        'accepted_expected_endpoint' if p==item['expected_endpoint_class'] else 'accepted_other_endpoint')
            assert policies['original']['accepted']==policies['cascade']['accepted']==policies['q30']['accepted']
            item['seeds'][seed]=policies
        del models
    for item in inputs:item.pop('x')
    result=dict(status='diagnostic_complete',completed_utc=datetime.now(timezone.utc).isoformat(),new_captures=len(sessions),
        new_fits=0,new_calibration_fits=0,seed_selection=False,accuracy_evaluated=False,sessions=sessions,inputs=inputs,
        seeds=['42','43','44'],policies=POLICIES,model_verification=model_verification,
        unique_connection_inputs=len(inputs),policy_input_outputs=len(inputs)*3*4,
        limitations=['Four fresh sessions of two additional public videos using the unchanged ready-button controller in one environment; not deployment accuracy.',
            'CDP target playback and individual googlevideo response attribution are separate evidence. Endpoint host does not identify the media content or exclude ads for every byte.',
            'First30-or500ms starts at connection onset, not playback onset or first media request. Initial probes/handshake/control traffic may dominate.',
            'Three seeds reuse the same captures. No model/gate/seed was chosen using these cases.',
            'NetLog is retrospective protocol/tuple admission; no live500ms classification SLA or reference XS quantization parity is established.'],
        source_sha256={str(p.relative_to(r.ROOT)):r.sha256(p) for p in sorted(sources)})
    r.runner.atomic_json(HERE/'exports.json',dict(rows=exports));r.runner.atomic_json(HERE/'readout.json',result)
    for s in sessions:print(s['experiment'],'playback',s['playback']['admitted'],'time',s['playback']['max_target_current_time'],
        s['folder'],'media responses',s['media_evidence'].get('admitted_response_count'))
    for x in inputs:print(x['experiment'],x['folder'],x['role'],x['prefix_packets'],round(x['raw_wait_ms'],3),
        {s:(x['seeds'][s]['q30']['prediction'],round(x['seeds'][s]['q30']['entropy_score'],4)) for s in result['seeds']})


if __name__=='__main__':
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    with torch.inference_mode(),torch.backends.nnpack.flags(enabled=False):main()
