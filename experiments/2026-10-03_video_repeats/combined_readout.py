"""Describe preserved playback diagnostics without new inference or pooled accuracy claims."""
from collections import Counter
from datetime import datetime,timezone
from pathlib import Path
import hashlib,json
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent.parent
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
read=lambda p:json.loads(p.read_text())
sources={Path(__file__)};sessions=[];inputs=[];contexts=[]
paths=[HERE.parent/'2026-10-03_video_probe/readout.json',HERE/'readout.json',HERE.parent/'2026-10-03_video_diversity/readout.json']
for path in paths:
 d=read(path);sources.add(path);assert d['status']=='diagnostic_complete' and d['new_fits']==0 and not d['seed_selection']
 for s in d['sessions']:
  name=s['experiment'];folder=s['folder'];base=HERE.parent/name;clientpath=base/'captures'/folder/'client.json';netpath=base/'captures'/folder/'netlog.json'
  for p in [clientpath,netpath,base/'plan.json',base/'captures/manifest.json']:
   relative=str(p.relative_to(ROOT));assert sha(p)==d['source_sha256'][relative];sources.add(p)
  client=read(clientpath);net=read(netpath);names={v:k for k,v in net['constants']['logEventTypes'].items()}
  video=s['playback']['requested_video_id'];display=({'M7lc1UVf-VE':'API 데모','GUqsH5y1j1M':'화성 착륙','wMnOo2zcjXA':'화성 헬리콥터'})[video]
  stage='초기 호출' if name=='2026-10-03_video_probe' else '준비 후 클릭' if name=='2026-10-03_video_ready_probe' else '반복' if name.endswith('video_repeats') else '콘텐츠 확장'
  key=name+'/'+folder
  sessions.append(dict(key=key,experiment=name,folder=folder,video_id=video,content=display,stage=stage,
    capture_quality_pass=s['capture_quality_pass'],controller_pass=s['controller_pass'],counts=s['counts'],playback=s['playback'],
    main_admitted=s['main_evidence']['admitted'],media_admitted_responses=s['media_evidence'].get('admitted_response_count',0),
    media_admitted_connections=len(s['media_evidence'].get('sessions',[]))))
  for x in [x for x in d['inputs'] if x['experiment']==name and x['folder']==folder]:
   assert x['expected_endpoint_class']=='youtube' and x['native_exporter_prefix_exact']
   assert x['playback_verified']==s['playback']['admitted']
   inputs.append({k:v for k,v in dict(x,key=key,content=display,stage=stage,video_id=video).items() if k!='raw_ppi'})
  for m in s['media_evidence'].get('sessions',[]):
   first=min((x for x in s['media_evidence']['rows'] if x['admitted'] and x['session_id']==m['session_id']),key=lambda x:x['target_request_send_netlog_time_ms'])
   t0=m['session_first_packet_netlog_time_ms']
   response=[e for e in net['events'] if e['source']['id']==m['session_id'] and names[e['type']]=='HTTP3_HEADERS_DECODED' and e.get('params',{}).get('stream_id')==first['quic_stream_id']]
   x,=[x for x in d['inputs'] if x['experiment']==name and x['folder']==folder and x['session_id']==m['session_id']]
   contexts.append(dict(key=key,video_id=video,content=display,stage=stage,playback_verified=s['playback']['admitted'],
     session_id=m['session_id'],host=x['host'],server_ip=x['tuple']['server_ip'],
     request_paths=m['session_request_path_counts'],first_media_request_ms_netlog=first['target_request_send_netlog_time_ms']-t0,
     first_media_response_headers_ms_netlog=min(float(e['time']) for e in response)-t0,
     prefix_packets=x['prefix_packets'],decision_wait_ms_pcap=x['raw_wait_ms'],trigger=x['trigger']))
assert len({s['key'] for s in sessions})==len(sessions)
assert len({(x['key'],x['session_id']) for x in inputs})==len(inputs)
summary={}
for role in ['main_document','media_endpoint']:
 selected=[x for x in inputs if x['role']==role and x['playback_verified']]
 summary[role]={seed:{policy:dict(connections=len(selected),**{outcome:sum(x['seeds'][seed][policy]['endpoint_outcome']==outcome for x in selected)
    for outcome in ['accepted_expected_endpoint','accepted_other_endpoint','rejected']}) for policy in ['original','temporal','cascade','q30']} for seed in ['42','43','44']}
result=dict(status='diagnostic_complete',completed_utc=datetime.now(timezone.utc).isoformat(),sessions=sessions,inputs=inputs,media_context=contexts,
 counts=dict(captured_sessions=len(sessions),verified_playback_sessions=sum(s['playback']['admitted'] for s in sessions),
  content_ids=len({s['video_id'] for s in sessions}),connection_inputs=len(inputs),policy_input_outputs=len(inputs)*12),
 verified_playback_summary=summary,new_inference=0,new_fits=0,
 limitations=['Counts describe this one-date, one-environment development probe; they are not deployment rates.',
  'Three seeds and four policies reuse each exact captured connection; neither adds independent sessions.',
  'Media endpoint attribution is independent of target playback and does not identify the selected content for every response.',
  'NetLog request/response offsets and PCAP waiting times use their respective clocks; no exact cross-clock payload-boundary claim.',
  'Different videos/sessions can change probing, server, handshake and transport timing; content is not isolated as the cause.'],
 source_sha256={str(p.relative_to(ROOT)):sha(p) for p in sorted(sources)})
(HERE/'combined_readout.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
print('Counts',result['counts'])
for role in summary:
 print(role,{seed:summary[role][seed]['q30'] for seed in summary[role]})
