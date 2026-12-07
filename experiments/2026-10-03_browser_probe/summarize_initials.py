"""Summarize observed CRYPTO ranges without inferring model accuracy or a fix."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    decoded = json.loads((HERE/'initials_readout.json').read_text())
    model_readout = json.loads((HERE/'readout.json').read_text())
    attributed = {r['folder']: r for r in model_readout['rows'] if r['status']=='diagnostic_complete'}
    rows = []
    for result in decoded['rows']:
        ref = attributed[result['folder']]
        pcap_key=f'experiments/2026-10-03_browser_probe/captures/{result["folder"]}/capture.pcap'
        assert result['pcap_sha256'] == model_readout['source_sha256'][pcap_key]
        client = ref['protocol_evidence']['client_ip']
        packets = [p for p in result['packets'] if p.get('ip.src') == [client] and 'quic.crypto.offset' in p][:2]
        assert len(packets) == 2
        hello, = [p for p in packets if '1' in p.get('tls.handshake.type', [])]
        total = int(hello['tls.handshake.length'][0]) + 4  # TLS type + uint24 length
        covered = set()
        datagrams = []
        for packet in packets:
            offsets = [int(x) for x in packet['quic.crypto.offset']]
            lengths = [int(x) for x in packet['quic.crypto.length']]
            assert len(offsets) == len(lengths)
            ranges = [dict(offset=o, length=n, end=o+n) for o,n in zip(offsets,lengths)]
            for item in ranges:
                covered.update(range(item['offset'],item['end']))
            clipped = [dict(**item, copied_at_most=max(0,min(item['length'],1499-min(item['offset'],1499))))
                       for item in ranges if item['end']>1499]
            datagrams.append(dict(frame=int(packet['frame.number'][0]),ranges_in_wire_order=ranges,
                descending_offset_steps=sum(b<a for a,b in zip(offsets,offsets[1:])),
                exceeds_existing_copy_capacity=clipped))
        assert covered == set(range(total)), 'First two datagrams do not cover complete ClientHello'
        assert hello['tls.handshake.extensions_server_name'] == [ref['protocol_evidence'].get('host') or ref['protocol_evidence']['session_hosts'][0]]
        rows.append(dict(folder=result['folder'],client=ref['client'],service=ref['service'],
            clienthello_bytes_including_header=total,fragment_count=sum(len(d['ranges_in_wire_order']) for d in datagrams),
            sni=hello['tls.handshake.extensions_server_name'][0],
            key_share_groups=hello.get('tls.handshake.extensions_key_share_group',[]),
            key_share_bytes=hello.get('tls.handshake.extensions_key_share_key_exchange_length',[]),
            full_contiguous_coverage_after_two_datagrams=True,datagrams=datagrams,
            exporter_has_quic_extension=ref['exporter_quic_version'] is not None,
            exporter_parsed_clienthello=ref['exporter_parsed_clienthello']))
    output = dict(status='independent_initial_decode_complete', version=decoded['version'], rows=rows,
        new_captures=0,new_fits=0,source_sha256={name:hashlib.sha256((HERE/name).read_bytes()).hexdigest()
            for name in ['initials_readout.json','readout.json','summarize_initials.py']},
        findings=['All six main-flow ClientHello messages independently reassembled from first two client datagrams with expected SNI.',
            'Browser messages contain many shuffled CRYPTO frames and are 1881–1948 bytes; curl messages use two sequential fragments and are 1505–1507 bytes.',
            'Both clients offer the same two recorded key-share groups. A crypto algorithm mismatch alone is not established.',
            'Missing exporter metadata is separate from model rejection; PPI input parity was already verified.',
            'Source-level buffer/cursor and cross-datagram issues require a runtime causal probe before calling the precise failure confirmed.'],
        references=['https://www.wireshark.org/docs/dfref/q/quic.html','https://www.wireshark.org/docs/dfref/t/tls.html'])
    (HERE/'initials_summary.json').write_text(json.dumps(output,ensure_ascii=False,indent=2)+'\n')
    for row in rows:
        print(row['folder'],row['clienthello_bytes_including_header'],row['fragment_count'],row['sni'])


if __name__ == '__main__':
    main()
