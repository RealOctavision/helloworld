"""Join CDP googlevideo response hashes to conservative NetLog HTTP/3 evidence.

This proves a /videoplayback endpoint response on an attributable connection.
It does not identify the selected video, distinguish advertisements, establish
playback, or label every connection opened by the page. Full signed URLs stay
inside the NetLog input and are never included in this helper's output.
"""
import argparse
from collections import defaultdict
import hashlib
import ipaddress
import json
from pathlib import Path
import re
from urllib.parse import urlsplit


def _sha(value):
    return hashlib.sha256(value.encode('utf-8')).hexdigest()


def _header(event, name):
    prefix = name.lower() + ': '
    return [line[len(prefix):] for line in event.get('params', {}).get('headers', [])
            if line.lower().startswith(prefix)]


def _endpoint(value):
    address, port = value.rsplit(':', 1)
    port = int(port)
    if not 1 <= port <= 65535:
        raise ValueError('Invalid endpoint port')
    return str(ipaddress.ip_address(address.strip('[]'))), port


def _is_media_host(host):
    return isinstance(host, str) and (host.lower() == 'googlevideo.com'
                                      or host.lower().endswith('.googlevideo.com'))


def _extract(data, responses):
    constants = data['constants']
    names = {value: key for key, value in constants['logEventTypes'].items()}
    begin = constants['logEventPhase']['PHASE_BEGIN']
    events, sources, urls = [], defaultdict(list), defaultdict(set)
    tuple_sessions = defaultdict(set)
    for original in data['events']:
        event = dict(original, name=names.get(original['type'], 'UNKNOWN'))
        events.append(event)
        sources[event['source']['id']].append(event)
        if event['name'] == 'URL_REQUEST_START_JOB' and event['phase'] == begin:
            url = event.get('params', {}).get('url')
            if isinstance(url, str):
                urls[_sha(url)].add(url)
        if event['name'] == 'QUIC_SESSION_PACKET_RECEIVED':
            p = event['params']
            key = (*_endpoint(p['self_address']), *_endpoint(p['peer_address']))
            tuple_sessions[key].add(event['source']['id'])
    command = constants.get('clientInfo', {}).get('command_line', '')
    bypass = sorted(set(re.findall(
        r'--(?:ignore-certificate-errors(?:-spki-list)?|allow-insecure-localhost)(?==|\s|$)', command)))
    eligible = [r for r in responses if _is_media_host(r.get('host'))
                and urlsplit(r.get('path', '')).path == '/videoplayback']
    counts = defaultdict(int)
    for response in eligible:
        counts[response.get('url_sha256')] += 1
    rows = []
    for response in eligible:
        digest = response.get('url_sha256')
        reasons = []
        row = dict(url_sha256=digest, host=response.get('host'), path='/videoplayback',
                   cdp_request_id=response.get('request_id'), cdp_status=response.get('status'),
                   cdp_protocol=response.get('protocol'), mime_type=response.get('mime_type'),
                   resource_type=response.get('resource_type'), admitted=False, reasons=reasons,
                   candidates=[])
        rows.append(row)
        if not isinstance(digest, str) or not re.fullmatch('[0-9a-f]{64}', digest):
            reasons.append('missing_or_invalid_cdp_url_sha256')
        if counts[digest] != 1:
            reasons.append('multiple_cdp_responses_for_exact_url')
        if response.get('scheme') not in ['https', 'https:'] or response.get('protocol') != 'h3':
            reasons.append('cdp_response_not_https_http3')
        status = response.get('status')
        if not isinstance(status, (int, float)) or not 200 <= status < 300:
            reasons.append('cdp_response_not_successful')
        if response.get('from_disk_cache') or response.get('from_service_worker'):
            reasons.append('cdp_response_from_cache_or_service_worker')
        try:
            peer = (str(ipaddress.ip_address(response['remote_ip_address'])), int(response['remote_port']))
            if not 1 <= peer[1] <= 65535:
                raise ValueError('Invalid port')
        except (KeyError, ValueError, TypeError):
            peer = None
            reasons.append('missing_or_invalid_cdp_peer')
        matches = urls.get(digest, set())
        if len(matches) != 1:
            reasons.append('no_unique_exact_url_in_netlog')
            continue
        url = next(iter(matches))
        target = urlsplit(url)
        authority = target.netloc.lower()
        request_path = (target.path or '/') + ('?' + target.query if target.query else '')
        if (target.scheme != 'https' or target.username or target.password
                or target.hostname != response.get('host') or target.path != '/videoplayback'
                or not _is_media_host(target.hostname)):
            reasons.append('cdp_and_netlog_endpoint_disagree')
            continue
        starts = [e for e in events if e['name'] == 'URL_REQUEST_START_JOB'
                  and e['phase'] == begin and e.get('params', {}).get('url') == url]
        for request_id in sorted({e['source']['id'] for e in starts}):
            request = sources[request_id]
            bad = []
            candidate = dict(request_id=request_id, admitted=False, reasons=bad)
            row['candidates'].append(candidate)
            bindings = [e for e in request if e['name'] == 'HTTP_STREAM_REQUEST_BOUND_TO_QUIC_SESSION']
            session_ids = sorted({e['params']['source_dependency']['id'] for e in bindings})
            sends = [e for e in request if e['name'] == 'HTTP_TRANSACTION_QUIC_SEND_REQUEST_HEADERS']
            request_urls = {e['params']['url'] for e in request
                            if e['name'] == 'URL_REQUEST_START_JOB' and e['phase'] == begin}
            candidate.update(session_ids=session_ids, request_url_sha256=sorted(_sha(u) for u in request_urls),
                request_error_codes=sorted({e['params']['net_error'] for e in request
                                           if e.get('params', {}).get('net_error', 0) != 0}))
            if len(session_ids) != 1:
                bad.append('missing_or_multiple_quic_sessions')
            if len(sends) != 1:
                bad.append('missing_or_multiple_quic_request_headers')
            if request_urls != {url} or any(e['name'] == 'URL_REQUEST_REDIRECTED' for e in request):
                bad.append('redirected_or_restarted_to_different_url')
            if bypass or not command:
                bad.append('certificate_bypass_or_missing_command_evidence')
            if len(session_ids) != 1 or len(sends) != 1:
                continue
            session_id, send = session_ids[0], sends[0]
            session = sources[session_id]
            stream = send.get('params', {}).get('quic_stream_id')
            method = _header(send, ':method')
            candidate.update(session_id=session_id, quic_stream_id=stream,
                             method=method[0] if len(method) == 1 else None)
            expected = [(':scheme', 'https'), (':authority', authority), (':path', request_path)]
            if stream is None or method not in [['GET'], ['POST']] or any(_header(send, k) != [v] for k, v in expected):
                bad.append('request_headers_do_not_identify_target_media_endpoint')
            session_begins = [e['params'] for e in session if e['name'] == 'QUIC_SESSION' and e['phase'] == begin]
            if (len(session_begins) != 1 or session_begins[0].get('host') != target.hostname
                    or session_begins[0].get('port') != (target.port or 443)):
                bad.append('session_origin_not_unambiguous_target')
            if (len(session_begins) != 1 or session_begins[0].get('cert_verify_flags') != 0
                    or session_begins[0].get('proxy_chain') != '[direct://]'):
                bad.append('nondefault_certificate_flags_or_nondirect_session')
            verified = [e for e in session if e['name'] == 'QUIC_SESSION_CERTIFICATE_VERIFIED']
            failed = [e for e in session if e['name'] == 'QUIC_SESSION_CERTIFICATE_VERIFY_FAILED']
            candidate['certificate_verified'] = bool(verified) and not failed
            if not candidate['certificate_verified']:
                bad.append('missing_or_failed_certificate_verification')
            decoded = [e for e in session if e['name'] == 'HTTP3_HEADERS_DECODED'
                       and e.get('params', {}).get('stream_id') == stream]
            statuses = [int(v) for e in decoded for v in _header(e, ':status') if re.fullmatch(r'\d{3}', v)]
            final_statuses = [s for s in statuses if s >= 200]
            candidate['http3_response_statuses'] = statuses
            if len(final_statuses) != 1 or not 200 <= final_statuses[0] < 300:
                bad.append('missing_or_non_success_http3_response')
            elif final_statuses[0] != status:
                bad.append('cdp_and_netlog_status_disagree')
            if not any(e['name'] == 'HTTP3_SETTINGS_RECEIVED' for e in session):
                bad.append('missing_http3_peer_settings')
            if decoded and float(decoded[0]['time']) < float(send['time']):
                bad.append('response_precedes_target_request')
            if decoded and not any(float(e['time']) <= float(decoded[-1]['time']) for e in verified):
                bad.append('certificate_not_verified_by_response')
            tuples = {(*_endpoint(e['params']['self_address']), *_endpoint(e['params']['peer_address']))
                      for e in session if e['name'] == 'QUIC_SESSION_PACKET_RECEIVED'}
            fields = ['client_ip', 'client_port', 'server_ip', 'server_port']
            candidate['observed_tuples'] = [dict(zip(fields, t)) for t in sorted(tuples)]
            if len(tuples) != 1:
                bad.append('missing_or_unstable_endpoint_tuple')
            else:
                observed = next(iter(tuples))
                candidate['tuple_session_ids'] = sorted(tuple_sessions[observed])
                if tuple_sessions[observed] != {session_id}:
                    bad.append('endpoint_tuple_shared_by_multiple_quic_sessions')
                if observed[2:] != peer:
                    bad.append('cdp_and_netlog_peer_disagree')
                if observed[3] != (target.port or 443):
                    bad.append('unexpected_server_port')
            migration_names = sorted({e['name'] for e in session if 'MIGRAT' in e['name']
                                      and e['name'] != 'QUIC_CONNECTION_MIGRATION_MODE'})
            candidate['migration_event_names'] = migration_names
            if migration_names:
                bad.append('migration_evidence_present')
            session_sends = [e for e in session if e['name'] == 'QUIC_CHROMIUM_CLIENT_STREAM_SEND_REQUEST_HEADERS']
            authorities = sorted({v for e in session_sends for v in _header(e, ':authority')})
            path_counts = defaultdict(int)
            for event in session_sends:
                paths = _header(event, ':path')
                path_counts[urlsplit(paths[0]).path if len(paths) == 1 else '<unverified>'] += 1
            packet_times = [float(e['time']) for e in session
                            if e['name'] in ['QUIC_SESSION_PACKET_SENT', 'QUIC_SESSION_PACKET_RECEIVED']]
            media_times = [float(e['time']) for e in session_sends
                           if any(urlsplit(p).path == '/videoplayback' for p in _header(e, ':path'))]
            candidate.update(authorities=authorities, session_request_header_count=len(session_sends),
                session_request_path_counts=dict(sorted(path_counts.items())),
                target_request_send_netlog_time_ms=float(send['time']),
                session_first_media_send_netlog_time_ms=min(media_times) if media_times else None,
                session_first_packet_netlog_time_ms=min(packet_times) if packet_times else None)
            if not session_sends or authorities != [authority] or any(not _header(e, ':authority') for e in session_sends):
                bad.append('missing_or_mixed_session_authority')
            matching = [e for e in session_sends if e.get('params', {}).get('quic_stream_id') == stream]
            if len(matching) != 1 or any(_header(matching[0], k) != [v] for k, v in expected) or _header(matching[0], ':method') != method:
                bad.append('request_and_session_stream_headers_disagree')
            candidate['admitted'] = not bad
            if candidate['admitted']:
                candidate.update(candidate['observed_tuples'][0])
        good = [c for c in row['candidates'] if c['admitted']]
        if len(good) != 1:
            reasons.append('no_unambiguous_successful_media_request')
        row['admitted'] = not reasons
        if row['admitted']:
            row.update({k: v for k, v in good[0].items() if k not in ['admitted', 'reasons']})
    admitted = [r for r in rows if r['admitted']]
    sessions = []
    for session_id in sorted({r['session_id'] for r in admitted}):
        members = [r for r in admitted if r['session_id'] == session_id]
        first = members[0]
        sessions.append(dict(session_id=session_id,
            **{k: first[k] for k in ['client_ip', 'client_port', 'server_ip', 'server_port',
                'authorities', 'session_request_header_count', 'session_request_path_counts',
                'session_first_media_send_netlog_time_ms', 'session_first_packet_netlog_time_ms']},
            admitted_response_count=len(members),
            response_url_sha256=[r['url_sha256'] for r in members],
            cdp_request_ids=[r['cdp_request_id'] for r in members],
            scope='Connection includes every recorded session request; prefix is not guaranteed media-content-only'))
    return dict(status='attribution_complete', admitted=bool(admitted), rows=rows, sessions=sessions,
                eligible_cdp_response_count=len(eligible), admitted_response_count=len(admitted),
                admitted_session_ids=sorted({r['session_id'] for r in admitted}),
                netlog_time_tick_offset_ms=constants.get('timeTickOffset'),
                browser_version=constants.get('clientInfo', {}).get('version'),
                certificate_bypass_flags=bypass,
                scope='Exact-URL media-endpoint HTTP3 attribution only; selected-video identity, advertisement identity, playback, capture quality and service label unverified',
                reasons=[] if admitted else ['no_admitted_media_responses'])


def evidence(netlog_path, client):
    """client is a controller dict, response list, or path to controller JSON."""
    netlog_path = Path(netlog_path)
    try:
        raw = netlog_path.read_bytes()
        if isinstance(client, (str, Path)):
            client = json.loads(Path(client).read_text())
        responses = client['network_responses'] if isinstance(client, dict) else client
        result = _extract(json.loads(raw), responses)
    except (OSError, ValueError, TypeError, KeyError, AttributeError, IndexError) as error:
        # Exception messages from URL parsers may contain a signed URL.
        return dict(status='attribution_failed', admitted=False, rows=[],
                    reasons=['unreadable_or_unsupported_evidence'], error_type=type(error).__name__,
                    netlog_path=str(netlog_path))
    result.update(netlog_path=str(netlog_path), netlog_sha256=hashlib.sha256(raw).hexdigest())
    return result


def self_check():
    """Exercise both actual video probes and evidence-removal regressions."""
    import copy
    parent = Path(__file__).parent.parent
    for directory, count in [('2026-10-03_video_probe', 2), ('2026-10-03_video_ready_probe', 4)]:
        folder = parent/directory/'captures/youtube_fullpage'
        data = json.loads((folder/'netlog.json').read_text())
        fixtures = json.loads((folder/'client.json').read_text())['network_responses']
        baseline = _extract(data, fixtures)
        assert baseline['admitted_response_count'] == count, directory
        assert len(baseline['sessions']) == 1, directory
        text = json.dumps(baseline)
        assert 'https://' not in text and '?expire=' not in text and '/videoplayback?' not in text
    names = {v: k for k, v in data['constants']['logEventTypes'].items()}
    for removed in ['HTTP3_HEADERS_DECODED', 'QUIC_SESSION_CERTIFICATE_VERIFIED',
                    'HTTP_STREAM_REQUEST_BOUND_TO_QUIC_SESSION', 'HTTP3_SETTINGS_RECEIVED']:
        altered = copy.deepcopy(data)
        altered['events'] = [e for e in altered['events'] if names[e['type']] != removed]
        assert not _extract(altered, fixtures)['admitted'], removed
    for key, bad in [('remote_ip_address', '192.0.2.1'), ('status', 503), ('protocol', 'h2'),
                     ('url_sha256', '0' * 64)]:
        altered = [dict(f, **{key: bad}) for f in fixtures]
        assert not _extract(data, altered)['admitted'], key
    assert not _extract(data, fixtures + copy.deepcopy(fixtures))['admitted']
    return ('Actual CDP + NetLog: first probe 2 responses / 1 session; ready probe 4 responses / 1 session. '
            'Missing HTTP3, certificate, binding/settings, wrong peer/status/protocol/hash and duplicate-URL '
            'mutations rejected. Endpoint attribution does not establish selected-video payload identity.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('netlog', nargs='?', type=Path)
    parser.add_argument('client', nargs='?', type=Path)
    parser.add_argument('--self-check', action='store_true')
    args = parser.parse_args()
    if args.self_check:
        print(self_check())
    elif args.netlog and args.client:
        print(json.dumps(evidence(args.netlog, args.client), indent=2))
    else:
        parser.error('Provide NetLog and client JSON paths, or --self-check')
