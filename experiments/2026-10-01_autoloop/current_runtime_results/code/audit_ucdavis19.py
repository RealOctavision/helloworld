"""Preserve source-flow partitions and audit inputs before any model fitting."""
import argparse
from collections import Counter,defaultdict
from datetime import datetime,timezone
import hashlib
import io
import json
from pathlib import Path
import zipfile
import numpy as np
from pilot_prepare import quality

CLASSES=['Google Doc','Google Drive','Google Music','Google Search','Youtube']
PARTITIONS=['pretraining','Retraining(human-triggered)','Retraining(script-triggered)']
EXPECTED=[[1221,1634,592,1915,1077],[15,18,15,15,20],[30]*5]


def parse_flow(blob):
    data=np.loadtxt(io.BytesIO(blob),ndmin=2)
    assert data.ndim==2 and data.shape[1]==4 and len(data)>0,'Expected nonempty four-column flow'
    assert np.isfinite(data).all(),'Nonfinite packet field'
    time,relative,size,direction=data.T
    assert relative[0]==0 and (relative[:30]>=0).all(),'Invalid prefix relative time'
    assert (size>0).all() and np.equal(size,np.floor(size)).all(),'Invalid packet size'
    assert np.isin(direction,[0,1]).all(),'Invalid direction'
    n=min(len(data),30);prefix=np.zeros((3,30),dtype=np.int32)
    ipt=np.rint(np.diff(relative[:n],prepend=0)*1000)
    assert max(float(ipt.max()),float(size[:n].max()))<=np.iinfo(np.int32).max,'Integer overflow'
    prefix[:,:n]=np.stack([ipt,2*direction[:n]-1,size[:n]]).astype(np.int32)
    rel=np.full(30,np.inf);rel[:n]=relative[:n]
    deadline=prefix*(rel<=1.0)[None,:]
    rounded_keep=(prefix[1]!=0)&(np.cumsum(prefix[0],dtype=np.int64)<=1000)
    assert quality(prefix[None])[0][0] and quality(deadline[None])[0][0]
    return prefix,deadline,rel,dict(packets=len(data),first_timestamp=float(time[0]),last_timestamp=float(time[-1]),
        duration=float(relative[-1]),first_direction=int(direction[0]),size_min=int(size.min()),size_max=int(size.max()),
        time_consistency_max_seconds=float(np.abs((time-time[0])-relative).max()),
        absolute_time_negative_pairs=int((np.diff(time)<0).sum()),relative_time_negative_pairs=int((np.diff(relative)<0).sum()),
        relative_time_negative_prefix_pairs=int((np.diff(relative[:n])<0).sum()),
        exact_deadline_packets=int((deadline[1]!=0).sum()),rounded_deadline_packets=int(rounded_keep.sum()),
        deadline_mask_differs=bool(np.any(rounded_keep!=(rel<=1.0))))


def collisions(records,key):
    groups=defaultdict(list)
    for r in records:groups[r[key]].append(r)
    repeated=[v for v in groups.values() if len(v)>1]
    cross=[v for v in repeated if len({r['partition'] for r in v})>1]
    return dict(unique=len(groups),duplicate_excess=sum(len(v)-1 for v in repeated),
        conflicting_label_groups=sum(len({r['class'] for r in v})>1 for v in repeated),
        cross_partition_groups=len(cross),cross_partition_rows=dict(Counter(r['partition'] for v in cross for r in v)),
        cross_partition_ids=[[r['id'] for r in v] for v in cross])


def main(root):
    raw=root/'raw';receipts=json.loads((root/'download_receipts.json').read_text())
    assert not (root/'inputs.npz').exists(),'Audit inputs already frozen'
    records=[];invalid=[];prefixes=[];deadlines=[];relative=[]
    for partition,expected in zip(PARTITIONS,EXPECTED):
        archive=raw/(partition+'.zip');assert hashlib.file_digest(archive.open('rb'),'sha256').hexdigest()==receipts[archive.name]['sha256']
        counts=Counter()
        with zipfile.ZipFile(archive) as z:
            names=z.namelist();assert len(names)==len(set(names))
            for name in sorted(names):
                member=z.getinfo(name)
                if member.is_dir():continue
                parts=Path(name).parts
                assert not Path(name).is_absolute() and '..' not in parts and len(parts)==3
                assert parts[0]==partition and parts[1] in CLASSES and name.endswith('.txt'),name
                assert member.file_size<100_000_000,'Unexpectedly large individual flow'
                counts[parts[1]]+=1;blob=z.read(name)
                try:prefix,deadline,rel,stats=parse_flow(blob)
                except (ValueError,AssertionError) as exc:
                    invalid.append(dict(id=name,error=str(exc)));continue
                identity='UCDAVIS19:'+name
                records.append(dict(id=identity,partition=partition,**{'class':parts[1]},
                    file_sha256=hashlib.sha256(blob).hexdigest(),
                    prefix_sha256=hashlib.sha256(prefix.astype('<i4').tobytes()).hexdigest(),
                    deadline_sha256=hashlib.sha256(deadline.astype('<i4').tobytes()).hexdigest(),**stats))
                prefixes.append(prefix);deadlines.append(deadline);relative.append(rel)
        assert [counts[c] for c in CLASSES]==expected,(partition,counts)
        print('UCDAVIS_PARTITION_AUDITED',partition,sum(counts.values()),flush=True)
    data=dict(X_prefix=np.stack(prefixes),X_1s=np.stack(deadlines),relative_seconds=np.stack(relative),
        id=np.array([r['id'] for r in records]),y=np.array([CLASSES.index(r['class']) for r in records],dtype=np.int8),
        partition=np.array([r['partition'] for r in records]),first_timestamp=np.array([r['first_timestamp'] for r in records]))
    assert len(set(data['id']))==len(records) and all(not a.dtype.hasobject for a in data.values())
    np.savez_compressed(root/'inputs.npz',**data)
    report=dict(status='stage_complete' if not invalid else 'input_anomalies_require_decision',new_fits=0,classes=CLASSES,
        valid_flows=len(records),invalid_flows=invalid,download_receipts=receipts,
        input_policy='First30 packets. Source0->-1,1->+1 follows published CESNET transfer adapter. Preserve supplied sizes without inferred header correction. Round relative-time differences in seconds to milliseconds; unchanged PPI quality must pass. Source packet order retained, no time sorting or negative-interval clamping. X_1s masks literal original relative time<=1.0 seconds before rounding; never re-crop X_1s using cumulative rounded intervals.',
        audit_revision='Initial whole-flow absolute/relative monotonicity check flagged938 flows, mostly outside the observed prefix. Diagnostic found9 prefixes with small negative relative deltas, all round to0ms under the published adapter. Validate actual30packet model inputs and record whole-flow timing irregularities separately. Initial audit and diagnostic preserved; no model scores observed.',
        limitations=['Packet-size measurement layer and physical client/server direction are not documented by the source README. This is not proven input equivalence to CESNET.',
            'File is the declared flow unit; session/capture independence is not established.',
            'Human83 and scripted150 flows are small author partitions; retain both as evaluation only.',
            'Different five-class task, not zero-shot evaluation of the existing20-class head.'],
        inputs_sha256=hashlib.file_digest((root/'inputs.npz').open('rb'),'sha256').hexdigest(),
        source_sha256=hashlib.file_digest(Path(__file__).open('rb'),'sha256').hexdigest(),
        collisions={k:collisions(records,k) for k in ['file_sha256','prefix_sha256','deadline_sha256']},partitions={})
    for partition in PARTITIONS:
        group=[r for r in records if r['partition']==partition]
        report['partitions'][partition]=dict(rows=len(group),classes=dict(Counter(r['class'] for r in group)),
            first_direction_counts=dict(Counter(r['first_direction'] for r in group)),
            dates_utc=dict(Counter(datetime.fromtimestamp(r['first_timestamp'],timezone.utc).strftime('%Y-%m-%d') for r in group)),
            size_min=min(r['size_min'] for r in group),size_max=max(r['size_max'] for r in group),
            full_packet_count_quantiles=np.quantile([r['packets'] for r in group],[0,.25,.5,.75,1]).tolist(),
            first_second_prefix_packet_count_quantiles=np.quantile([r['exact_deadline_packets'] for r in group],[0,.25,.5,.75,1]).tolist(),
            deadline_rounding_changed_flows=sum(r['deadline_mask_differs'] for r in group),
            absolute_time_irregular_flows=sum(r['absolute_time_negative_pairs']>0 for r in group),
            relative_time_irregular_flows=sum(r['relative_time_negative_pairs']>0 for r in group),
            relative_time_irregular_prefix_flows=sum(r['relative_time_negative_prefix_pairs']>0 for r in group),
            max_time_consistency_error_seconds=max(r['time_consistency_max_seconds'] for r in group))
    (root/'flow_manifest.json').write_text(json.dumps(records,indent=2))
    (root/'audit.json').write_text(json.dumps(report,indent=2))
    print('UCDAVIS_AUDIT_BEGIN');print(json.dumps(report));print('UCDAVIS_AUDIT_END',flush=True)


def self_check():
    prefix,deadline,rel,stats=parse_flow(b'100 0 100 1\n101 1 150 0\n101.0001 1.0001 200 1\n')
    assert prefix[:,2].tolist()==[0,1,200] and not deadline[:,2].any() and deadline[1,:2].tolist()==[1,-1]
    assert stats['deadline_mask_differs'] and stats['exact_deadline_packets']==2
    p,_,_,stats=parse_flow(b'100 0 100 1\n100.1 0.1 150 0\n100.099997 0.099997 200 1\n')
    assert p[0,2]==0 and stats['relative_time_negative_prefix_pairs']==1
    for bad in [b'100 0 100\n',b'100 0 0 1\n',b'100 0 100 2\n',b'100 0 100 1\n99 -1 100 0\n']:
        try:parse_flow(bad)
        except (ValueError,AssertionError):pass
        else:raise AssertionError('Malformed flow accepted')
    print('PASS: four-column validation, direction mapping, exact1s boundary and malformed-input refusal')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path);parser.add_argument('--self-check',action='store_true');args=parser.parse_args()
    if args.self_check:self_check()
    elif args.root:main(args.root)
    else:parser.error('--root required')
