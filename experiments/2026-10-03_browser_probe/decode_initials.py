"""Independently inspect only the already-attributed public-page QUIC flows."""
import hashlib
import json
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
FIELDS = ['frame.number', 'frame.time_relative', 'ip.src', 'ip.dst',
          'udp.srcport', 'udp.dstport', 'udp.length', 'quic.version',
          'quic.long.packet_type', 'quic.dcid', 'quic.scid',
          'quic.crypto.offset', 'quic.crypto.length', 'quic.crypto.fragment.count',
          'quic.crypto.fragment', 'quic.crypto.reassembled_in',
          'quic.decryption_failed', 'tls.handshake.type', 'tls.handshake.length',
          'tls.handshake.extensions_server_name', 'tls.handshake.extensions_alpn_str',
          'tls.handshake.extensions_key_share_group',
          'tls.handshake.extensions_key_share_key_exchange_length']


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    image = subprocess.check_output(['docker', 'image', 'inspect',
        'quic-capstone-analysis:20261003', '--format', '{{.Id}}'], text=True).strip()
    base = ['docker', 'run', '--rm', '--network', 'none', '--cap-drop', 'ALL',
            '--security-opt', 'no-new-privileges', '--read-only']
    version = subprocess.check_output(base + [image, '--version'], text=True).splitlines()[0]
    rows = []
    for row in json.loads((HERE/'readout.json').read_text())['rows']:
        if row['status'] != 'diagnostic_complete':
            continue
        folder = HERE/'captures'/row['folder']
        p = row['protocol_evidence']
        pair = (f'((ip.src=={p["client_ip"]} && udp.srcport=={p["client_port"]} && '
                f'ip.dst=={p["server_ip"]} && udp.dstport=={p["server_port"]}) || '
                f'(ip.dst=={p["client_ip"]} && udp.dstport=={p["client_port"]} && '
                f'ip.src=={p["server_ip"]} && udp.srcport=={p["server_port"]}))')
        # Read all frames so QUIC decryption and TLS reassembly retain context.
        # Output only the selected tuple's long headers / TLS handshake evidence.
        command = base + ['--mount', f'type=bind,src={folder/"capture.pcap"},dst=/input.pcap,readonly',
                          image, '-n', '-2', '-r', '/input.pcap', '-Y',
                          pair + ' && (quic.version || tls.handshake.type)', '-T', 'json']
        for field in FIELDS:
            command += ['-e', field]
        result = subprocess.run(command, capture_output=True, text=True, check=True)
        output = folder/'initials_tshark.json'
        output.write_text(result.stdout)
        (folder/'initials_tshark.log').write_text(result.stderr)
        packets = [x['_source']['layers'] for x in json.loads(result.stdout)]
        rowout = dict(folder=row['folder'],command=command,pcap_sha256=sha(folder/'capture.pcap'),
                      decoded_sha256=sha(output), packets=packets)
        rows.append(rowout)
        print(row['folder'], json.dumps(packets[:6], ensure_ascii=False), flush=True)
    (HERE/'initials_readout.json').write_text(json.dumps(dict(
        status='decoded', image_id=image, version=version,
        readout_sha256=sha(HERE/'readout.json'), script_sha256=sha(Path(__file__)), rows=rows), indent=2)+'\n')


if __name__ == '__main__':
    main()
