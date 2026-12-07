"""Controlled endpoint-label consistency and approximate action/prefix chronology."""
from datetime import datetime
import json
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'2026-10-03_input_contract'))
import replay as r
from pcap_to_predictions import SERVICE_MAP


def main():
    rows=[];sources=[Path(__file__),SERVICE_MAP]
    for experiment in ['2026-10-03_document_probe','2026-10-03_spotify_repeats']:
        folder=HERE.parent/experiment;result=r.READ(folder/'readout.json');sources.append(folder/'readout.json')
        for row in result['rows']:
            if row['status']!='diagnostic_complete':continue
            capture=folder/'captures'/row['folder'];client=r.READ(capture/'client.json');proof=row['protocol_evidence']
            host,=proof['session_hosts'];expected,=r.domain_candidates(host)
            target={(proof['client_ip'],proof['client_port']),(proof['server_ip'],proof['server_port'])}
            packets=[e for e in r.packet_events(capture/'capture.pcap') if {e[1],e[2]}==target and e[3]>0]
            assert len(packets)>=30
            decision_wall_ms=packets[29][0]/1000
            anchor_ms=datetime.fromisoformat(client['started_utc'].replace('Z','+00:00')).timestamp()*1000
            other=[q for q in client['requests'] if not(q['root_frame'] and q['resource_type']=='Document')]
            first=min(q['elapsed_ms'] for q in other)
            gap=anchor_ms+first-decision_wall_ms
            # This is an approximate cross-clock ordering diagnostic, not an SLA.
            # Date is millisecond-resolution; callback time is before its CDP command.
            net=r.READ(capture/'netlog.json');names={v:k for k,v in net['constants']['logEventTypes'].items()}
            incoming=[e for e in packets[:30] if e[1]==(proof['server_ip'],proof['server_port'])]
            received=[e for e in net['events'] if e['source']['id']==proof['session_id']
                      and names[e['type']]=='QUIC_SESSION_PACKET_RECEIVED'][:len(incoming)]
            assert [e['params']['size'] for e in received]==[e[3] for e in incoming]
            offset=int(net['constants']['timeTickOffset'])
            residual=[int(e['time'])+offset-p[0]/1000 for e,p in zip(received,incoming)]
            policy_results={}
            for name,p in row['policies'].items():
                policy_results[name]=dict(**p,endpoint_outcome='rejected' if not p['accepted']
                    else 'accepted_expected_endpoint' if p['prediction']==expected else 'accepted_other_endpoint')
            rows.append(dict(experiment=experiment,folder=row['folder'],condition=row['condition'],expected_endpoint_class=expected,
                verified_host=host,policies=policy_results,first_nonmain_action_minus_prefix_ms=round(gap,3),
                approximate_order='action_after_prefix_over5ms' if gap>5 else 'action_before_prefix_over5ms' if gap < -5 else 'within5ms_unresolved',
                netlog_pcap_first_prefix_incoming_size_sequence_exact=True,
                netlog_wall_minus_pcap_ms_range=[min(residual),max(residual)],
                raw_wait_ms=row['raw_wait_ms'],main_connection_request_count=row['main_connection_request_count'],
                sources=dict(client_sha256=r.sha256(capture/'client.json'),pcap_sha256=r.sha256(capture/'capture.pcap'),netlog_sha256=r.sha256(capture/'netlog.json'))))
    replication={}
    for condition in ['document_only','fullpage']:
        selected=[row for row in rows if row['experiment']=='2026-10-03_spotify_repeats' and row['condition']==condition]
        replication[condition]={outcome:sum(row['policies']['q30']['endpoint_outcome']==outcome for row in selected)
             for outcome in ['rejected','accepted_expected_endpoint','accepted_other_endpoint']}
    r.runner.atomic_json(HERE/'endpoint_readout.json',dict(status='diagnostic_complete',rows=rows,spotify_replication=replication,
        timing_order_counts={order:sum(row['approximate_order']==order for row in rows) for order in sorted({x['approximate_order'] for x in rows})},
        new_fits=0,scope='Controlled public homepage endpoints with independent NetLog attribution and unique CESNET service-map domain match. Not aggregate actual-app accuracy.',
        timing_limitations=['Approximate wall/monotonic alignment uses controller start Date and elapsed performance.now. Five-ms band is a diagnostic margin, not a proven synchronization bound.',
            'First-prefix incoming sizes/timeTickOffset are checked for clock-consistency evidence. This is not a clock-drift calibration or online execution latency measurement.',
            'A post-prefix policy action cannot be used as evidence that policy caused the earlier input difference; single-session pairs also vary naturally.'],
        source_sha256={str(p.relative_to(r.ROOT)):r.sha256(p) for p in sources}))
    print('Replication:',replication)
    for row in rows:
        print(row['folder'],row['policies']['q30']['endpoint_outcome'],row['first_nonmain_action_minus_prefix_ms'],
              [round(x,3) for x in row['netlog_wall_minus_pcap_ms_range']])


if __name__=='__main__':main()
