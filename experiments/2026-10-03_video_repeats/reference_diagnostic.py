"""Descriptive raw-PPI comparison; no classifier fitting, new captures or input selection."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib, json
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
LAB=ROOT/'experiments/2026-10-01_autoloop'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
read=lambda p:json.loads(p.read_text())

def cropped(x):
    assert x.shape[1:]==(3,30) and np.issubdtype(x.dtype,np.integer)
    return x*((np.cumsum(x[:,0],axis=1,dtype=np.int64)<=500)&(x[:,1]!=0))[:,None,:]

def features(x):
    valid=x[:,1]!=0;n=valid.sum(1);assert (n>0).all()
    server=x[:,1]==-1;has_server=server.any(1)
    first_server=np.argmax(server,axis=1)
    first_ms=np.take_along_axis(np.cumsum(x[:,0],axis=1),first_server[:,None],axis=1)[:,0].astype(float)
    first_ms[~has_server]=np.nan
    return dict(packet_count=n.astype(float),encoded_ipt_span_ms=x[:,0].sum(1).astype(float),
        server_packet_fraction=server.sum(1)/n,
        large_payload_fraction=((x[:,2]>=1200)&valid).sum(1)/n,
        zero_ipt_fraction=((x[:,0]==0)&valid).sum(1)/n,
        mean_payload_bytes=x[:,2].sum(1)/n,
        initial_client_packet_count=np.where(has_server,first_server,n).astype(float),
        first_server_encoded_delay_ms=first_ms)

def summary(x):
    y=x[np.isfinite(x)]
    return dict(n=len(y),quantiles=dict(zip(['min','p05','p25','median','p75','p95','max'],
        np.quantile(y,[0,.05,.25,.5,.75,.95,1]).tolist())))

def main():
    sources={Path(__file__)}
    protocol=ROOT/'experiments/2026-10-03_input_contract/frozen_protocol.json';sources.add(protocol)
    classes=read(protocol)['class_order'];assert classes[1]=='youtube'
    datasets=[('january_clean_source','data/train_seed42.npz','data_manifest.json',
        'January 2025 clean source rows before original-model 25% SIZE augmentation; not the exact augmented training array.'),
        ('temporal_training_source','deadline_temporal_data/seed42/train_seed42.npz','deadline_temporal_data/seed42/data_manifest.json',
        'Actual temporal source training rows: 50% January 2025 plus 50% June–December 2024; comparison cropped to 500ms although training used 1000ms.'),
        ('may_known_cached_pool','current_runtime_results/deadline_temporal_gate_cpu_cost/202505_known_pool.npz',None,
        'Existing 512-row May 2025 known performance pool; 77 YouTube rows, descriptive subset, not complete May population.')]
    refs={};rawrefs={};frefs={}
    for name,relative,manifest_relative,scope in datasets:
        p=LAB/relative;sources.add(p)
        if manifest_relative:
            mp=LAB/manifest_relative;sources.add(mp);m=read(mp)
            assert m['classes']==classes
            artifact_key=p.name
            assert sha(p)==m['artifacts'][artifact_key]
        else:
            mp=p.parent/'plan.json';sources.add(mp)
            expected=next(c['pool_sha256'] for c in read(mp)['cases'] if c['name']=='202505_known')
            assert sha(p)==expected
        with np.load(p,allow_pickle=False) as d:
            x=cropped(d['X']);y=d['y'];assert ((y>=0)&(y<len(classes))).all()
            f=features(x[y==1]);frefs[name]=f;rawrefs[name]=(x,y)
            refs[name]=dict(path=str(p.relative_to(ROOT)),sha256=sha(p),scope=scope,total_rows=len(y),
                youtube_rows=int((y==1).sum()),youtube_features={k:summary(v) for k,v in f.items()})
    rows=[]
    readouts=[ROOT/'experiments'/name/'readout.json' for name in
        ['2026-10-03_video_probe','2026-10-03_video_repeats','2026-10-03_video_diversity']]
    for p in readouts:
        if not p.exists():continue
        d=read(p);assert d['status']=='diagnostic_complete';sources.add(p)
        for item in d['inputs']:
            x=np.array(item['raw_ppi'],dtype=np.int32)[None]
            assert x.shape==(1,3,30) and int((x[0,1]!=0).sum())==item['prefix_packets']
            assert np.array_equal(x,cropped(x))
            f={k:float(v[0]) for k,v in features(x).items()};comparisons={}
            for name,(rx,ry) in rawrefs.items():
                sig=np.all(rx[:,1:,:3]==x[0,1:,:3],axis=(1,2))
                comparisons[name]=dict(first_three_direction_size_signature_counts={
                    'youtube':int((sig&(ry==1)).sum()),'all_known':int(sig.sum()),
                    'by_class':{classes[i]:int((sig&(ry==i)).sum()) for i in range(len(classes)) if (sig&(ry==i)).any()}},
                    empirical_youtube_percentile_le={k:float((frefs[name][k][np.isfinite(frefs[name][k])]<=v).mean()*100)
                        for k,v in f.items() if np.isfinite(v)})
            rows.append(dict(experiment=item['experiment'],folder=item.get('folder'),role=item['role'],
                session_id=item['session_id'],playback_verified=item['playback_verified'],
                raw_event_wait_ms=item['raw_wait_ms'],trigger=item['trigger'],features=f,
                first_three_direction_size=x[0,1:,:3].tolist(),q30={seed:item['seeds'][seed]['q30'] for seed in d['seeds']},
                comparisons=comparisons))
    result=dict(status='diagnostic_complete',completed_utc=datetime.now(timezone.utc).isoformat(),
        purpose='Locate descriptive source-domain differences in already captured video prefixes before choosing further model work.',
        preprocessing='RAW IPT(ms), DIR(client +1), UDP payload SIZE(bytes), max30. References use inclusive cumulative integer IPT<=500ms. Captures were already cut using raw microseconds<=500000 before adjacent IPT floor. No model transform, scaling or fitted normalization.',
        metrics_note='Empirical percentile is percentage of reference YouTube rows with feature <= observed value, including ties; it is not a statistical p-value. First-three DIR/SIZE signature is post-observation descriptive, not a prespecified novelty test.',
        first_server_missing_note='Reference rows without observed server packet excluded from first-server delay quantiles and percentile denominator.',
        new_captures=0,new_fits=0,classification_accuracy_evaluated=False,references=refs,rows=rows,
        limits=['PCAP and pstats extraction agreement is demonstrated on the admitted captures. This comparison does not prove official XS producer parity.',
            'Reference cropping uses stored integer IPT. XS raw timestamps are unavailable here; differences near500ms cannot establish a matched raw-time population.',
            'Same first-three DIR/SIZE signature occurs in the accepted buffering-only media and rejected playback media, so it is insufficient by itself to explain rejection.',
            'Small targeted captures and cached reference populations do not establish deployment error rate, causal mechanism or ideal model architecture.',
            'No source PCAP-to-XS row pairs are available in these reference artifacts; quantization/source semantics remain explicitly unresolved.'],
        sources_sha256={str(p.relative_to(ROOT)):sha(p) for p in sorted(sources)})
    out=HERE/'reference_diagnostic.json';out.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    print('Saved',out,'references',len(refs),'connection rows',len(rows))
    for r in rows:
        if r['role']=='media_endpoint':print(r['experiment'],r['folder'],r['session_id'],r['features'],r['comparisons']['january_clean_source']['empirical_youtube_percentile_le'])

if __name__=='__main__':main()
