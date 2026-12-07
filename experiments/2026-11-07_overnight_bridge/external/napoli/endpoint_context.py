"""Which authenticated service endpoints did the one-sided mobile captures actually contact?
Audit the discard reason and app-versus-endpoint labels. No classifier outputs are calculated.
"""
from collections import Counter
import csv,json,sys
from unittest.mock import patch
import historical as leg
from extract import decode as standard
from extract import ext,HERE,WORK,digest

def main():
    src=json.loads((HERE/'source_lock.json').read_text())
    rfc=json.loads((HERE/'extraction.json').read_text())
    old=json.loads((HERE/'legacy_extraction.json').read_text())
    counts=Counter();rows=[]
    for idx,rec in enumerate(src['files']):
        buf=(WORK/f'{idx:04}.json').read_bytes()
        assert digest(buf)==rfc['receipts'][idx]['sha256']==old['receipts'][idx]['sha256']
        for key,r in json.loads(buf).items():
            if key.rsplit(',',1)[-1].strip()!='17':continue
            flags=r['packet_data']['packet_dir']
            metadata=r['flow_metadata']
            activity=metadata.get('BF_activity','').lower()
            is_call=(metadata.get('BF_label_source')=='netstat' and metadata.get('BF_labeling_type')=='exact'
                     and metadata.get('BF_label')=='Meet' and activity in ('audiocall','videocall'))
            captured=[];original=ext.service
            def capture(host):
                name=original(host)
                captured.append(name);return name
            for protocol,fun in [('RFC_h3',standard),('legacy',leg.decode)]:
                captured.clear()
                with patch.object(ext,'service',side_effect=capture):
                    reason,_=fun(key,r)
                if reason!='one_direction':continue
                assert len(captured)==1 and captured[0] in ext.NAMES
                first=r['packet_data']['L4_raw_payload'][0]
                version=protocol if protocol=='RFC_h3' else ('Q050' if bytes(first[1:5])==b'Q050' else 'draft29')
                name=captured[0]
                n=len(flags)
                counts[version, 'exact_meet_call' if is_call else 'other',name,
                       'up_only_full_record' if len(set(flags))==1 else 'up_only_first30']+=1
                rows.append((idx,version,is_call,name,n,int(metadata.get('DF_num_packets',-1))))
    assert sum(v for k,v in counts.items() if k[0]=='RFC_h3')==rfc['reasons']['one_direction']
    assert sum(v for k,v in counts.items() if k[0]!='RFC_h3')==old['reasons']['one_direction']
    import numpy as np
    report=dict(eligible_for_model=0,technical_note='Restricted to locally authenticated handshakes where the official extractor rejected only for one direction. Counts do not imply successful calls or flows representative of the network.',
                sessions_with_authenticated_endpoints=len({r[0] for r in rows}),
                exact_meet_call_sessions=len({r[0] for r in rows if r[2]}),
                endpoint_sequence_length_quantiles=np.quantile([r[4] for r in rows],[0,.25,.5,.75,1]).tolist(),
                authors_downlink_packet_count_zero=sum(r[5]==0 for r in rows),
                counts=[dict(version=k[0],context=k[1],service=k[2],evidence=k[3],n=v) for k,v in sorted(counts.items())],
                inputs={p:digest((HERE/p).read_bytes()) for p in ['extraction.json','legacy_extraction.json','endpoint_context.py']})
    ext.bind(HERE/'endpoint_context.json',report)
    print('sessions',report['sessions_with_authenticated_endpoints'],report['exact_meet_call_sessions'],'flow count',len(rows))
if __name__=='__main__':main()
