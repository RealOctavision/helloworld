"""Conservative main-document HTTP/3 attribution for this bounded browser probe.

Admission here is protocol/endpoint evidence, not a service label or PCAP quality
check. The caller must independently check capture loss and match the tuple.
"""
import argparse
from collections import defaultdict
import hashlib
import ipaddress
import json
from pathlib import Path
import re
from urllib.parse import urlsplit


def _header(event, name):
    prefix = name.lower() + ': '
    return [line[len(prefix):] for line in event.get('params', {}).get('headers', [])
            if line.lower().startswith(prefix)]


def _endpoint(value):
    address, port = value.rsplit(':', 1)
    address, port = str(ipaddress.ip_address(address.strip('[]'))), int(port)
    if not 1 <= port <= 65535:
        raise ValueError('Invalid endpoint port')
    return address, port


def _extract(data, url):
    target = urlsplit(url)
    if target.scheme != 'https' or not target.hostname or target.username or target.password:
        raise ValueError('Expected a credential-free HTTPS target URL')
    authority = target.netloc.lower()
    request_path = (target.path or '/') + ('?' + target.query if target.query else '')
    constants = data['constants']
    names = {value: key for key, value in constants['logEventTypes'].items()}
    begin = constants['logEventPhase']['PHASE_BEGIN']
    events, sources = [], defaultdict(list)
    for original in data['events']:
        event = dict(original, name=names[original['type']])
        events.append(event)
        sources[event['source']['id']].append(event)
    command = constants.get('clientInfo', {}).get('command_line', '')
    bypass = sorted(set(re.findall(r'--(?:ignore-certificate-errors(?:-spki-list)?|allow-insecure-localhost)(?==|\s|$)', command)))
    starts = [e for e in events if e['name'] == 'URL_REQUEST_START_JOB'
              and e['phase'] == begin and e.get('params', {}).get('url') == url]
    request_ids = sorted({e['source']['id'] for e in starts})
    candidates = []
    for request_id in request_ids:
        request = sources[request_id]
        reasons = []
        bindings = [e for e in request if e['name'] == 'HTTP_STREAM_REQUEST_BOUND_TO_QUIC_SESSION']
        session_ids = sorted({e['params']['source_dependency']['id'] for e in bindings})
        sends = [e for e in request if e['name'] == 'HTTP_TRANSACTION_QUIC_SEND_REQUEST_HEADERS']
        redirects = [e.get('params', {}).get('location') for e in request if e['name'] == 'URL_REQUEST_REDIRECTED']
        request_urls = sorted({e['params']['url'] for e in request
                              if e['name'] == 'URL_REQUEST_START_JOB' and e['phase'] == begin})
        errors = [dict(event=e['name'], time=e['time'], net_error=e['params']['net_error'])
                  for e in request if e.get('params', {}).get('net_error', 0) != 0]
        row = dict(request_id=request_id, session_ids=session_ids, request_urls=request_urls,
                   redirects=redirects, request_errors=errors, admitted=False, reasons=reasons)
        candidates.append(row)
        if len(session_ids) != 1:
            reasons.append('missing_or_multiple_quic_sessions')
        if len(sends) != 1:
            reasons.append('missing_or_multiple_quic_request_headers')
        if redirects or request_urls != [url]:
            reasons.append('redirected_or_restarted_to_different_url')
        if not any(e['params'].get('request_type') == 'main frame' for e in starts if e['source']['id'] == request_id):
            reasons.append('not_verified_main_frame')
        if bypass or not command:
            reasons.append('certificate_bypass_or_missing_command_evidence')
        if len(session_ids) != 1 or len(sends) != 1:
            continue
        session_id, send = session_ids[0], sends[0]
        session = sources[session_id]
        stream_id = send.get('params', {}).get('quic_stream_id')
        row.update(session_id=session_id, quic_stream_id=stream_id)
        if stream_id is None or any(_header(send, key) != [value] for key, value in
                                   [(':method', 'GET'), (':scheme', 'https'),
                                    (':authority', authority), (':path', request_path),
                                    ('sec-fetch-dest', 'document')]):
            reasons.append('request_headers_do_not_identify_target_document')
        sessions_begin = [e['params'] for e in session if e['name'] == 'QUIC_SESSION' and e['phase'] == begin]
        row['session_hosts'] = sorted({p.get('host', '') for p in sessions_begin})
        if len(sessions_begin) != 1 or sessions_begin[0].get('host') != target.hostname or sessions_begin[0].get('port') != (target.port or 443):
            reasons.append('session_origin_not_unambiguous_target')
        if len(sessions_begin) != 1 or sessions_begin[0].get('cert_verify_flags') != 0 or sessions_begin[0].get('proxy_chain') != '[direct://]':
            reasons.append('nondefault_certificate_flags_or_nondirect_session')
        verified = [e for e in session if e['name'] == 'QUIC_SESSION_CERTIFICATE_VERIFIED']
        failures = [e for e in session if e['name'] == 'QUIC_SESSION_CERTIFICATE_VERIFY_FAILED']
        row['certificate_verified'] = bool(verified) and not failures
        row['certificate_verified_events'] = [dict(time=e['time'], params=e.get('params', {})) for e in verified]
        row['certificate_failure_count'] = len(failures)
        if not row['certificate_verified']:
            reasons.append('missing_or_failed_certificate_verification')
        decoded = [e for e in session if e['name'] == 'HTTP3_HEADERS_DECODED'
                   and e.get('params', {}).get('stream_id') == stream_id]
        statuses = [int(value) for e in decoded for value in _header(e, ':status') if re.fullmatch(r'\d{3}', value)]
        final_statuses = [status for status in statuses if status >= 200]
        row.update(http3_response_statuses=statuses, http3_response_received=bool(final_statuses),
                   http_status=final_statuses[0] if len(final_statuses) == 1 else None,
                   negotiated_versions=sorted({e['params']['version'] for e in session if e['name'] == 'QUIC_SESSION_VERSION_NEGOTIATED'}))
        if len(final_statuses) != 1 or not 200 <= final_statuses[0] < 300:
            reasons.append('missing_or_non_success_http3_response')
        if not any(e['name'] == 'HTTP3_SETTINGS_RECEIVED' for e in session):
            reasons.append('missing_http3_peer_settings')
        if decoded and float(decoded[0]['time']) < float(send['time']):
            reasons.append('response_precedes_target_request')
        if decoded and not any(float(e['time']) <= float(decoded[-1]['time']) for e in verified):
            reasons.append('certificate_not_verified_by_response')
        tuples = set()
        for event in session:
            if event['name'] == 'QUIC_SESSION_PACKET_RECEIVED':
                params = event['params']
                tuples.add((*_endpoint(params['self_address']), *_endpoint(params['peer_address'])))
        fields = ['client_ip', 'client_port', 'server_ip', 'server_port']
        row['observed_tuples'] = [dict(zip(fields, item)) for item in sorted(tuples)]
        if len(tuples) != 1:
            reasons.append('missing_or_unstable_endpoint_tuple')
        elif row['observed_tuples'][0]['server_port'] != (target.port or 443):
            reasons.append('unexpected_server_port')
        if len(tuples) == 1:
            shared = {e['source']['id'] for e in events if e['name'] == 'QUIC_SESSION_PACKET_RECEIVED'
                      and (*_endpoint(e['params']['self_address']), *_endpoint(e['params']['peer_address'])) in tuples}
            row['tuple_session_ids'] = sorted(shared)
            if shared != {session_id}:
                reasons.append('endpoint_tuple_shared_by_multiple_quic_sessions')
        migrations = [dict(event=e['name'], time=e['time'], params=e.get('params', {}))
                      for e in session if 'MIGRAT' in e['name'] and e['name'] != 'QUIC_CONNECTION_MIGRATION_MODE']
        row['migration_events'] = migrations
        if migrations:
            reasons.append('migration_evidence_present')
        # Read actual headers on this session; do not attach all browser flows to the page label.
        session_sends = [e for e in session if e['name'] == 'QUIC_CHROMIUM_CLIENT_STREAM_SEND_REQUEST_HEADERS']
        authorities = sorted({value for e in session_sends for value in _header(e, ':authority')})
        row.update(authorities=authorities, coalesced_authorities=len(authorities) > 1,
                   session_request_header_count=len(session_sends),
                   session_close_events=[dict(time=e['time'], params=e.get('params', {}))
                                         for e in session if e['name'] == 'QUIC_SESSION_CLOSED'])
        if not session_sends or authorities != [authority] or any(not _header(e, ':authority') for e in session_sends):
            reasons.append('missing_or_mixed_session_authority')
        row['admitted'] = not reasons
        if row['admitted']:
            row.update(row['observed_tuples'][0])
    good = [row for row in candidates if row['admitted']]
    result = dict(url=url, admitted=len(good) == 1, request_ids=request_ids,
                  candidates=candidates, certificate_bypass_flags=bypass,
                  browser_version=constants.get('clientInfo', {}).get('version'),
                  scope='NetLog protocol/endpoint attribution only; capture quality and service class unverified',
                  reasons=[] if len(good) == 1 else ['no_unambiguous_successful_main_document'],
                  failed_request_ids=[row['request_id'] for row in candidates if not row['admitted']])
    if len(good) == 1:
        result.update({key: value for key, value in good[0].items() if key not in ['reasons', 'request_urls']})
    return result


def evidence(path, url):
    """Return JSON-compatible evidence, preserving rejected/malformed attempts."""
    path = Path(path)
    try:
        raw = path.read_bytes()
        result = _extract(json.loads(raw), url)
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as error:
        return dict(url=url, admitted=False, reasons=['unreadable_or_unsupported_netlog'],
                    error=f'{type(error).__name__}: {error}', netlog_path=str(path))
    result.update(netlog_path=str(path), netlog_sha256=hashlib.sha256(raw).hexdigest())
    return result


def self_check():
    """A valid document must stop admitting when HTTP/3 or success evidence vanishes."""
    import copy
    from tempfile import TemporaryDirectory
    source = Path(__file__).parent/'captures/spotify_chromium_fullpage/netlog.json'
    data = json.loads(source.read_text())
    url = 'https://open.spotify.com/'
    original = _extract(data, url)
    assert original['admitted'] and original['http_status'] == 200
    event_types = data['constants']['logEventTypes']
    with TemporaryDirectory() as folder:
        path = Path(folder)/'synthetic.json'
        for removed in ['HTTP3_HEADERS_DECODED', 'QUIC_SESSION_CERTIFICATE_VERIFIED',
                        'HTTP_STREAM_REQUEST_BOUND_TO_QUIC_SESSION']:
            altered = copy.deepcopy(data)
            altered['events'] = [e for e in altered['events'] if e['type'] != event_types[removed]]
            path.write_text(json.dumps(altered))
            assert not evidence(path, url)['admitted'], removed
        altered = copy.deepcopy(data)
        for event in altered['events']:
            if event['type'] == event_types['HTTP3_HEADERS_DECODED'] and event['source']['id'] == original['session_id']:
                event['params']['headers'] = [':status: 503']
        path.write_text(json.dumps(altered))
        assert not evidence(path, url)['admitted'], 'HTTP/3 error response admitted'
    return 'Valid actual trace admitted; missing HTTP/3, certificate, binding and 503 mutations rejected.'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path', nargs='?', type=Path)
    parser.add_argument('url', nargs='?')
    parser.add_argument('--self-check', action='store_true')
    args = parser.parse_args()
    if args.self_check:
        print(self_check())
    elif args.path and args.url:
        print(json.dumps(evidence(args.path, args.url), indent=2))
    else:
        parser.error('Provide path and URL, or --self-check')
