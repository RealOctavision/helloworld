"""Fixed uniform Week47 sample, using random permutations before any scores."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import pilot_prepare

READ=lambda p:json.loads(Path(p).read_text())


def parse_ppi(texts, lengths):
    result=np.zeros((len(texts),3,30),dtype=np.int32)
    for i,(text,length) in enumerate(zip(texts,lengths)):
        value=json.loads(text)
        assert isinstance(value,list) and len(value)==3
        assert all(isinstance(channel,list) for channel in value)
        n=len(value[0]);assert 0<=n<=30 and all(len(channel)==n for channel in value)
        assert all(isinstance(v,int) and not isinstance(v,bool) and -(2**31)<=v<2**31 for channel in value for v in channel)
        result[i,:,:n]=value
        assert int(np.count_nonzero(result[i,1]))==int(length)
    return result


def keep_smallest(previous, incoming, count):
    combined=incoming if previous is None else {k:np.concatenate([previous[k],incoming[k]]) for k in incoming}
    if len(combined['rank'])>count:
        keep=np.argpartition(combined['rank'],count-1)[:count]
        combined={k:v[keep] for k,v in combined.items()}
    order=np.argsort(combined['rank'])
    return {k:v[order] for k,v in combined.items()}


def main(root):
    import pandas as pd
    out=root/'cross_period_quic22';policy=READ(out/'policy.json');count=policy['rows_per_group']
    references=READ(out/'references.json')
    assert pilot_prepare.sha256(out/'policy.json')==references['policy_sha256']
    assert pilot_prepare.sha256(__file__)==references['source_sha256'][Path(__file__).name]
    assert pilot_prepare.sha256(pilot_prepare.__file__)==references['source_sha256']['pilot_prepare.py']
    assert READ(out/'download_queue.json')['status']=='stage_complete'
    receipts=READ(out/'download_receipts.json');assert receipts['status']=='stage_complete'
    statistics=READ(out/'stats-week.json');support={name:int(v['saved']) for kind in ['apps','backgrounds'] for name,v in statistics[kind].items()}
    assert sum(support.values())==statistics['global']['total-saved']==44187841
    classes=policy['classes'];mapping=policy['app_codes'];assert len(classes)==20
    totals={'known':sum(support.get(name,0) for name in classes)}
    totals['outside']=sum(support.values())-totals['known']
    priorities={label:np.random.default_rng(policy['seeds'][label]).permutation(total) for label,total in totals.items()}
    offsets=dict.fromkeys(totals,0);selected=dict.fromkeys(totals);seen=Counter();dates=Counter();file_rows={};quality_reasons=Counter();checked=0;time_excluded=0;started=time.monotonic()
    class_index={name:i for i,name in enumerate(classes)}
    for receipt in sorted(receipts['files'],key=lambda r:r['path']):
        path=out/'raw'/receipt['path'];assert path.stat().st_size==receipt['bytes']
        with path.open('rb') as handle:assert hashlib.file_digest(handle,'sha256').hexdigest()==receipt['sha256']
        file_date=path.name[6:14];assert file_date in [f'202211{d}' for d in range(21,28)];file_rows[file_date]=0
        for frame in pd.read_csv(path,usecols=['ID','APP','TIME_FIRST','PPI','PPI_LEN'],dtype={'ID':'uint64','APP':str,'TIME_FIRST':str,'PPI':str,'PPI_LEN':'int16'},keep_default_na=False,chunksize=100000):
            seen.update(frame['APP'].value_counts().to_dict());file_rows[file_date]+=len(frame)
            app=frame['APP'].map(mapping);assert app.notna().all(),'Unmapped official APP'
            first=frame['TIME_FIRST'];assert first.str.fullmatch(r'2022-\d{2}-\d{2}T(?:[01]\d|2[0-3]):[0-5]\d:[0-5]\d(?:\.\d{1,6})?').all()
            date=first.str[:10].str.replace('-','',regex=False);dates.update(date.value_counts().to_dict())
            in_period=date.between('20221121','20221127').to_numpy();time_excluded+=int((~in_period).sum())
            known=frame['APP'].isin(classes).to_numpy()
            for label,group in [('known',known),('outside',~known)]:
                indices=np.flatnonzero(group);start=offsets[label];offsets[label]+=len(indices)
                ranks=priorities[label][start:offsets[label]];assert len(ranks)==len(indices)
                cutoff=selected[label]['rank'][-1] if selected[label] is not None and len(selected[label]['rank'])==count else totals[label]
                possible=(ranks<cutoff)&in_period[indices];indices=indices[possible];ranks=ranks[possible]
                if not len(indices):continue
                candidates=frame.iloc[indices];x=parse_ppi(candidates['PPI'].to_numpy(),candidates['PPI_LEN'].to_numpy())
                valid,reasons=pilot_prepare.quality(x);checked+=len(x)
                for reason,mask in reasons.items():quality_reasons[reason]+=int(mask.sum())
                incoming=dict(X=x[valid],source_id=candidates['ID'].to_numpy()[valid],app=app.iloc[indices].to_numpy(dtype=np.int16)[valid],
                    y=candidates['APP'].map(class_index).fillna(-1).to_numpy(dtype=np.int64)[valid],
                    date=date.iloc[indices].to_numpy(dtype='U8')[valid],file_date=np.full(int(valid.sum()),file_date,dtype='U8'),
                    time_first=candidates['TIME_FIRST'].to_numpy(dtype='U26')[valid],rank=ranks[valid])
                selected[label]=keep_smallest(selected[label],incoming,count)
            if sum(file_rows.values())%1000000<100000:
                print('QUIC22_PREPARE_PROGRESS',json.dumps(dict(rows=sum(file_rows.values()),selected={k:len(v['rank']) if v is not None else 0 for k,v in selected.items()},quality_checked=checked,seconds=time.monotonic()-started)),flush=True)
        print('QUIC22_PREPARE_DAY',file_date,file_rows[file_date],flush=True)
    assert offsets==totals and seen==Counter(support),(offsets,totals,seen-Counter(support),Counter(support)-seen)
    assert all(len(v['rank'])==count for v in selected.values())
    arrays={key:np.concatenate([selected[label][key] for label in ['known','outside']]) for key in selected['known'] if key!='rank'}
    arrays['id']=np.char.add('CESNET-QUIC22:',arrays['source_id'].astype(str))
    assert len(np.unique(arrays['id']))==len(arrays['id'])==2*count
    assert pilot_prepare.quality(arrays['X'])[0].all() and not any(v.dtype.hasobject for v in arrays.values())
    assert ((arrays['date']>='20221121')&(arrays['date']<='20221127')).all()
    known=arrays['y']>=0;codes=np.array([mapping[c] for c in classes]);assert np.array_equal(arrays['app'][known],codes[arrays['y'][known]])
    assert not np.isin(arrays['app'][~known],codes).any()
    npz=out/'cohort_raw.npz';assert not npz.exists(),'Refusing to overwrite frozen cohort'
    np.savez_compressed(npz,**arrays)
    report=dict(status='stage_complete',policy=policy,rows=len(arrays['id']),cohort_sha256=pilot_prepare.sha256(npz),
        source_rows=sum(file_rows.values()),source_app_counts=dict(seen),source_file_rows=file_rows,source_start_date_counts=dict(dates),
        excluded_start_date_rows=time_excluded,quality_checked_competitive_rows=checked,quality_reasons_on_checked_rows=dict(quality_reasons),
        quality_scope='Only rows whose preassigned rank could enter the sample require PPI validation. This is not a full-population quality prevalence estimate.',
        known_class_support={c:int((arrays['y']==i).sum()) for i,c in enumerate(classes)},
        sampled_app_support={name:int((arrays['app']==code).sum()) for name,code in mapping.items()},
        sampled_start_date_counts=dict(Counter(arrays['date'].tolist())),source_files=receipts['files'],
        source_sha256=pilot_prepare.sha256(__file__),quality_sha256=pilot_prepare.sha256(pilot_prepare.__file__),elapsed_seconds=time.monotonic()-started)
    (out/'cohort_manifest.json').write_text(json.dumps(report,indent=2))
    print('QUIC22_COHORT_COMPLETE',json.dumps(dict(rows=report['rows'],sha256=report['cohort_sha256'],class_support=report['known_class_support'],excluded_start_dates=time_excluded)),flush=True)


def self_check():
    texts=[json.dumps([[0,10],[1,-1],[1200,25]]),json.dumps([[0,10],[1,-1],[1200,0]])]
    x=parse_ppi(texts,[2,2]);assert x.shape==(2,3,30) and pilot_prepare.quality(x)[0].tolist()==[True,False]
    rank=np.random.default_rng(20261013).permutation(103);eligible=np.arange(103)%7!=0;state=None
    for start in range(0,103,11):
        idx=np.arange(start,min(start+11,103));cutoff=state['rank'][-1] if state is not None and len(state['rank'])==9 else 103
        idx=idx[(rank[idx]<cutoff)&eligible[idx]]
        state=keep_smallest(state,dict(rank=rank[idx],id=idx),9)
    expected=np.flatnonzero(eligible)[np.argsort(rank[eligible])[:9]]
    assert np.array_equal(state['id'],expected)
    for bad in ['[[0],[1],[1.5]]','[[0],[1,1],[1200]]']:
        try:parse_ppi([bad],[1])
        except AssertionError:pass
        else:raise AssertionError('Malformed source PPI accepted')
    print('PASS: raw variable-length padding, unchanged quality rejection, streaming selection equals full valid-population rank sample, malformed PPI refusal')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path);parser.add_argument('--self-check',action='store_true');args=parser.parse_args()
    if args.self_check:self_check()
    elif args.root:main(args.root)
    else:parser.error('--root required')
