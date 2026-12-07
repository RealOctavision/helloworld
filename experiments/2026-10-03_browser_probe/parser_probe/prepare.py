"""Create reproducible offline diagnostic copies; never edits pinned vendor files."""
import hashlib, json, socket, struct
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
VENDOR=ROOT/'pilot/exporter/vendor/ipfixprobe'
Q=VENDOR/'src/plugins/process/quic/src'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
rows=json.loads((HERE.parent/'readout.json').read_text())['rows']
inputs=[]
for row in rows:
    if row['status']!='diagnostic_complete':continue
    case=row['folder'];p=HERE.parent/'captures'/case/'capture.pcap';proof=row['protocol_evidence']
    wanted=(proof['client_ip'],proof['client_port'],proof['server_ip'],proof['server_port'])
    raw=p.read_bytes();endian='<' if raw[:4] in (b'\xd4\xc3\xb2\xa1', b'\x4d\x3c\xb2\xa1') else '>'
    assert struct.unpack(endian+'I',raw[20:24])[0]==1
    pos=24;frame=0;selected=[]
    while pos<len(raw) and len(selected)<2:
        sec,sub,n,wire=struct.unpack_from(endian+'IIII',raw,pos);pos+=16
        packet=raw[pos:pos+n];pos+=n;frame+=1
        if len(packet)<42 or packet[12:14]!=b'\x08\x00':continue
        ip=packet[14:];ihl=(ip[0]&15)*4
        if ip[9]!=17:continue
        src,dst=socket.inet_ntoa(ip[12:16]),socket.inet_ntoa(ip[16:20])
        sport,dport,ulen,_=struct.unpack_from('!HHHH',ip,ihl)
        if (src,sport,dst,dport)!=wanted:continue
        payload=ip[ihl+8:ihl+ulen];assert len(payload)==ulen-8
        out=HERE/'inputs'/case/f'packet{len(selected)+1}.bin';out.parent.mkdir(parents=True,exist_ok=True);out.write_bytes(payload)
        selected.append(dict(frame_number=frame,payload_length=len(payload),path=str(out.relative_to(HERE)),sha256=sha(out)))
    assert len(selected)==2
    decoded=json.loads((p.parent/'initials_tshark.json').read_text())
    indexed={int(d['_source']['layers']['frame.number'][0]):d['_source']['layers'] for d in decoded}
    for item in selected:
        layers=indexed[item['frame_number']]
        assert layers['quic.long.packet_type']==['0']
        item['crypto_ranges']=[dict(offset=int(a),length=int(b)) for a,b in zip(layers.get('quic.crypto.offset',[]),layers.get('quic.crypto.length',[]))]
    inputs.append(dict(case=case,tuple=list(wanted),pcap_sha256=sha(p),packets=selected))
original=(Q/'quic_parser.cpp').read_text();header=(Q/'quic_parser.hpp').read_text()
# Instrumentation is identical for all variants and only logs values/control-flow.
instrumented=original.replace('if (!quic_create_initial_secrets()) {','DEBUG_MSG("TRACE initial_attempt\\n");\n\tif (!quic_create_initial_secrets()) {',1)
for old,stage in [('if (!quic_decrypt_initial_header(payload_pointer, offset)) {','secrets_ok'),('if (!quic_decrypt_payload()) {','header_ok'),('if (!quic_reassemble_frames()) {','decrypt_ok'),('if (!quic_parse_tls()) {','reassemble_ok')]:
    assert old in instrumented
    instrumented=instrumented.replace(old,f'DEBUG_MSG("TRACE {stage}\\n");\n\t'+old,1)
instrumented=instrumented.replace('// 1 if CH or SH parsed','DEBUG_MSG("TRACE tls_ok\\n");\n\t// 1 if CH or SH parsed',1)
instrumented=instrumented.replace('uint32_t frame_length = quic_get_variable_length(start, offset);','uint32_t frame_length = quic_get_variable_length(start, offset);\n\tuint32_t original_frame_length = frame_length;\n\tDEBUG_MSG("TRACE crypto offset=%u length=%u input_cursor=%llu\\n", frame_offset, frame_length, (unsigned long long)offset);',1)
instrumented=instrumented.replace('memcpy(assembled_payload + frame_offset, start + offset, frame_length);','DEBUG_MSG("TRACE crypto_after_clamp offset=%u copied_length=%u original_length=%u\\n", frame_offset, frame_length, original_frame_length);\n\tmemcpy(assembled_payload + frame_offset, start + offset, frame_length);',1)
instrumented=instrumented.replace('DEBUG_MSG("Wrong Frame type read during frames assemble\\n");','DEBUG_MSG("Wrong Frame type read during frames assemble byte=%u cursor=%llu\\n", *current, (unsigned long long)offset);',1)
variants={}
for name in ['baseline1500','buffer4096','cursor_only1500']:
    out=HERE/'sources'/name;out.mkdir(parents=True,exist_ok=True)
    h=header.replace('#define CURRENT_BUFFER_SIZE 1500','#define CURRENT_BUFFER_SIZE 4096') if name=='buffer4096' else header
    c=instrumented
    if name=='cursor_only1500':
        before='quic_crypto_len += frame_length;\n\toffset += frame_length;\n\treturn;'
        after='quic_crypto_len += frame_length;\n\toffset += original_frame_length;\n\treturn;'
        assert c.count(before)==1;c=c.replace(before,after,1)
    (out/'quic_parser.hpp').write_text(h);(out/'quic_parser.cpp').write_text(c)
    variants[name]={f:sha(out/f) for f in ['quic_parser.hpp','quic_parser.cpp']}
manifest=dict(status='prepared',diagnostic_only=True,production_fix=False,vendor_commit='7af7f3aa6c766087e441f550c60cc8a40a09cfb1',
    source_sha256={str(p.relative_to(ROOT)):sha(p) for p in [Q/'quic_parser.hpp',Q/'quic_parser.cpp',VENDOR/'src/plugins/process/common/tlsParser/tls_parser.cpp',VENDOR/'src/plugins/process/common/tlsParser/tls_parser.hpp',VENDOR/'src/core/utils.cpp']},
    variants=variants,inputs=inputs,harness_sha256=sha(HERE/'harness.cpp'),prepare_sha256=sha(Path(__file__)),
    scope='First two client Initial datagrams of six already-attributed public-page flows; packet-local parser recreated with DCID persistence only after detection.')
(HERE/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
print('Prepared',len(inputs),'flows x',len(variants),'diagnostic variants.')
