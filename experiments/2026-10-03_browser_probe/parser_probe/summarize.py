"""Focused integrity checks and compact causal findings for the completed offline probe."""
import hashlib,json,re
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
m=json.loads((HERE/'manifest.json').read_text());r=json.loads((HERE/'results.json').read_text())
assert r['manifest_sha256']==sha(HERE/'manifest.json')
for path,digest in m['source_sha256'].items():assert sha(ROOT/path)==digest,('vendor changed',path)
for variant,files in m['variants'].items():
 for file,digest in files.items():assert sha(HERE/'sources'/variant/file)==digest
 assert sha(HERE/'build'/variant)==r['executable_sha256'][variant]
assert len(r['results'])==18
inputs={x['case']:x for x in m['inputs']}
compact=[]
for item in r['results']:
 case=item['case'];variant=item['variant'];out=HERE/'results'/variant/case
 assert sha(out/'trace.log')==item['trace_sha256']
 assert sha(out/'result.jsonl')==item['result_sha256']
 assert len(item['packets'])==2
 assert all(p['parsed_ch']==0 and p['parsed_initial']==0 and p['sni']=='' for p in item['packets'])
 first=item['packets'][0];trace=(out/'trace.log').read_text().split('PACKET_END 1')[0]
 assert 'TRACE decrypt_ok' in trace
 expected=variant!='baseline1500' or case.endswith('_curl')
 assert first['detected']==expected,(case,variant)
 assert item['packets'][1]['detected'] is False
 if expected:
  assert 'TRACE reassemble_ok' in trace and 'Wrong Frame type' not in trace
 else:
  assert 'TRACE reassemble_ok' not in trace and 'Error, reassembling' in trace
 bad=re.search(r'Wrong Frame type read during frames assemble byte=(\d+) cursor=(\d+)',trace)
 compact.append(dict(case=case,variant=variant,packet1_detected=first['detected'],packet2_detected=item['packets'][1]['detected'],
    initial_decryption_succeeded=True,packet1_frame_reassembly_succeeded='TRACE reassemble_ok' in trace,
    first_invalid_frame=dict(byte=int(bad[1]),payload_cursor=int(bad[2])) if bad else None,
    parsed_clienthello=False,sni='',trace_sha256=item['trace_sha256']))
for row in m['inputs']:
 assert sha(HERE.parent/'captures'/row['case']/'capture.pcap')==row['pcap_sha256']
 for packet in row['packets']:assert sha(HERE/packet['path'])==packet['sha256']
summary=dict(status='verified',diagnostic_only=True,production_fix=False,total_flow_variant_runs=18,total_packet_evaluations=36,
 image_id=r['image_id'],results_sha256=sha(HERE/'results.json'),manifest_sha256=sha(HERE/'manifest.json'),summarizer_sha256=sha(Path(__file__)),
 attribution_sources={str(p.relative_to(ROOT)):sha(p) for p in [HERE.parent/'readout.json',HERE.parent/'initials_readout.json']},
 source_line_evidence={
  'packet_local_parser':'quic.cpp:356', 'extension_admission':'quic.cpp:537-542',
  'buffer_size_1500':'quic_parser.hpp:45', 'frame_offset_and_length_clipping':'quic_parser.cpp:990-991',
  'input_cursor_uses_clipped_length':'quic_parser.cpp:1000', 'unsupported_frame_rejection':'quic_parser.cpp:1034-1036',
  'reassembly_counters_reset':'quic_parser.cpp:1006-1007','buffer_reset':'quic_parser.cpp:1048-1053',
  'tls_header_optional_before_full_parse':'tls_parser.cpp:138-153','admission_requires_header_optional':'quic_parser.cpp:1380-1382'},
 conclusions=[
  'For these three browser first Initial datagrams, AEAD decryption succeeds in the pinned parser; failure is within CRYPTO frame reassembly.',
  'Advancing the input cursor by clipped destination-copy length misreads remaining CRYPTO content as frame types when stream offsets exceed the 1499-byte copy boundary.',
  'Either buffer enlargement alone or cursor correction alone restores QUIC detection for all three browser first datagrams; this isolates the observed missing-extension mechanism.',
  'All three curl first datagrams already yield detection despite incomplete ClientHello. Detection is not proof of complete TLS ClientHello parsing.',
  'None of the three diagnostic variants restores parsed_ch or SNI for any of six flows; packet-local partial CRYPTO reassembly remains insufficient.',
  'No production exporter, vendor file, model, thresholds, or recorded model inputs were changed. Variants are diagnostic only.'],
 limitations=[
  'Only first two attributed client Initial datagrams per flow were replayed, not the entire exporter lifecycle.',
  'The harness recreates public QUICParser calls and conditional DCID persistence; it does not exercise flow cache or extension serialization.',
  'DEBUG tracing was added identically to source copies. The cursor-only variant is not a validated safe fix for malformed or adversarial inputs.',
  'A complete bounded flow-level reassembler and regression evaluation remain future work.'],rows=compact)
(HERE/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
print('Verified: 18 offline flow-variant runs, 36 packets; browser detection 0/3 -> 3/3 for either diagnostic intervention; complete ClientHello 0/6 throughout; vendor unchanged.')
