"""Post-result chronology explaining why the two media prefixes are not equivalent."""
from datetime import datetime,timezone
from pathlib import Path
import hashlib,json
HERE=Path(__file__).resolve().parent
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
d=json.loads((HERE/'readout.json').read_text());rows=[];sources={HERE/'readout.json',Path(__file__)}
for s in d['sessions']:
 p=HERE.parent/s['experiment']/'captures'/s['folder']/'netlog.json';sources.add(p);n=json.loads(p.read_text())
 names={v:k for k,v in n['constants']['logEventTypes'].items()}
 for m in s['media_evidence']['sessions']:
  match=[x for x in s['media_evidence']['rows'] if x['admitted'] and x['session_id']==m['session_id']]
  first=min(match,key=lambda x:x['target_request_send_netlog_time_ms']);t0=m['session_first_packet_netlog_time_ms']
  responses=[e for e in n['events'] if e['source']['id']==m['session_id'] and names[e['type']]=='HTTP3_HEADERS_DECODED'
      and e.get('params',{}).get('stream_id')==first['quic_stream_id']]
  x,=[x for x in d['inputs'] if x['experiment']==s['experiment'] and x['session_id']==m['session_id']]
  rows.append(dict(experiment=s['experiment'],playback_verified=s['playback']['admitted'],
    session_id=m['session_id'],session_request_path_counts=m['session_request_path_counts'],
    first_media_request_ms_netlog=first['target_request_send_netlog_time_ms']-t0,
    first_media_response_headers_ms_netlog=min(float(e['time']) for e in responses)-t0,
    prefix_packets=x['prefix_packets'],decision_wait_ms_pcap=x['raw_wait_ms'],trigger=x['trigger'],
    q30={seed:x['seeds'][seed]['q30'] for seed in d['seeds']}))
result=dict(status='diagnostic_complete',created_utc=datetime.now(timezone.utc).isoformat(),rows=rows,
 question='Why must the differing classifications not be attributed solely to the playback-control change?',
 interpretations=['Initial media connection includes generate_204 and reaches500ms with29 observed payload packets; ready-button media connection has videoplayback paths only and reaches30 packets in91.352ms.',
   'NetLog records first media response headers528ms vs82ms after each first packet. This supports different early traffic composition; it is not exact decrypted payload mapping or calibrated cross-clock timing.',
   'Main pinned IP, DNS/media probing, random handshake content, transport timing and fresh sessions can differ. These two attempts are not a matched causal play/pause experiment.',
   'A media endpoint can be classified before user-visible playback. Target video playback and endpoint classification must be assessed separately.'],
 source_sha256={str(p.relative_to(HERE.parent.parent)):sha(p) for p in sorted(sources)})
(HERE/'prefix_context.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
print([(x['experiment'],x['prefix_packets'],x['decision_wait_ms_pcap'],x['first_media_response_headers_ms_netlog']) for x in rows])
