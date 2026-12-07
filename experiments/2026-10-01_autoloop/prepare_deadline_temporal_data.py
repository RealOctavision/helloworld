"""One fixed100k temporal mixture; reuse verified quality, sampling and SIZE helpers."""
import argparse,hashlib,json,shutil,zipfile
from pathlib import Path
import numpy as np
import tables
from prepare_loop_data import HERE,ROOT,SOURCE,SOURCE_SHA,quality,read_selected,artifact_summary,sha256
from run_scaled_size_mixture import mixture

MONTHS=[f'2024{m:02d}' for m in range(6,13)]
QUOTAS=[358]+[357]*6
READ=lambda p:json.loads(Path(p).read_text())


def sample(pool,seed,classes,quotas):
    rng=np.random.default_rng(seed);selected=[]
    for label in range(classes):
        for month,n in enumerate(quotas):
            rows=np.flatnonzero((pool['y']==label)&(pool['month']==month))
            if len(rows)<n:raise ValueError(f'Insufficient class{label}/month{month}: {len(rows)}<{n}')
            selected.extend(rng.permutation(rows)[:n])
    return np.asarray(selected,dtype=np.int64)


def main():
    out=HERE/'deadline_temporal_data/seed42';out.mkdir(parents=True,exist_ok=False)
    original=READ(HERE/'data_manifest.json');past_path=HERE/'current_runtime_results/temporal_sampling/data_manifest.json';past=READ(past_path)
    assert original['source_sha256_verified_during_preparation'] and original['source_sha256']==past['source_sha256']==SOURCE_SHA
    assert SOURCE.stat().st_size==original['source_bytes']==3544625537
    classes,codes=original['classes'],original['codes'];assert len(classes)==len(codes)==20
    excluded=[]
    for item in past['exclusions']:
        path=ROOT/item['path'];assert sha256(path)==item['artifact_sha256']
        with np.load(path,allow_pickle=False) as a:excluded.append(np.concatenate([a[k].astype(np.uint32) for k in item['fields']]))
    excluded=np.unique(np.concatenate(excluded))
    clean_path=HERE/'data/train_seed42.npz';assert sha256(clean_path)=='98aaf386285f33474a346c537998f9650de673cf15e260164b982183504bb315'
    with np.load(clean_path,allow_pickle=False) as a:clean=dict(a)
    first=np.concatenate([np.flatnonzero(clean['y']==c)[:2500] for c in range(20)])
    january={k:v[first] for k,v in clean.items()};assert np.char.startswith(january['date'],'202501').all()
    pools={k:[] for k in ['day','row','y','month']};dates=[];daily={};mapping=np.full(max(codes)+1,-1,np.int64);mapping[codes]=np.arange(20)
    with tables.open_file(SOURCE,'r') as h5:
        for table in sorted(h5.root.flows._f_iter_nodes(),key=lambda n:n._v_name):
            date=table._v_name.removeprefix('D')
            if date[:6] not in MONTHS:continue
            di=len(dates);dates.append(date);app,ids=table.col('APP'),table.col('ID')
            candidates=np.flatnonzero(np.isin(app,codes)&~np.isin(ids,excluded));good,_=quality(table.read_coordinates(candidates,field='PPI'));rows=candidates[good]
            for key,value in [('day',np.full(len(rows),di,np.uint16)),('row',rows.astype(np.uint32)),('y',mapping[app[rows]]),('month',np.full(len(rows),MONTHS.index(date[:6]),np.uint8))]:pools[key].append(value)
            daily[date]=len(rows)
            if date.endswith('01') or date.endswith('31'):print('TEMPORAL_DATA_SCAN',date,len(rows),flush=True)
        pool={k:np.concatenate(v) for k,v in pools.items()};support={m:np.bincount(pool['y'][pool['month']==i],minlength=20).tolist() for i,m in enumerate(MONTHS)}
        assert support==past['historical_eligible_per_class_by_month'],'Historical eligibility changed'
        selected=sample(pool,42,20,QUOTAS);historical=read_selected(h5,dates,{k:pool[k][selected] for k in ['day','row']});historical['y']=pool['y'][selected]
    assert not np.intersect1d(historical['id'],excluded).size
    raw={k:np.concatenate([january[k],historical[k]]) for k in january};order=np.argsort(raw['y'],kind='stable');raw={k:v[order] for k,v in raw.items()}
    assert len(raw['id'])==len(np.unique(raw['id']))==100000 and np.array_equal(np.bincount(raw['y']),[5000]*20)
    assert np.array_equal(raw['app'],np.asarray(codes)[raw['y']]) and quality(raw['X'])[0].all()
    for label in range(20):
        subset=raw['date'][raw['y']==label];assert np.char.startswith(subset,'202501').sum()==2500
        assert [int(np.char.startswith(subset,m).sum()) for m in MONTHS]==QUOTAS
    data,mask=mixture(raw);old_aug_path=HERE/'frozen_public_train_seed42.npz';assert sha256(old_aug_path)=='04a5bab5394eda1ec3e19476fb9f0d178ccab870d2c22666df359b2aa5241033'
    with np.load(old_aug_path,allow_pickle=False) as old:
        retained=np.char.startswith(data['date'],'202501');assert retained.sum()==50000
        for key in data:assert np.array_equal(data[key][retained],old[key][first]),key
    train=out/'train_seed42.npz';np.savez_compressed(train,**data)
    validation=HERE/'data/validation.npz';assert sha256(validation)=='4b271a7d9f62b0439094f1a1fd889bf37d0aef93a735054fd7a24b31f1c2e844';shutil.copyfile(validation,out/validation.name)
    manifest=dict(classes=classes,codes=codes,seed=42,prepare_script_sha256=sha256(__file__),source_sha256=SOURCE_SHA,source_bytes=SOURCE.stat().st_size,
        source_verification='Reuse previouslyverified H5 SHA256; currentbytes checked; exactmonthlyeligible counts reproduced. H5 not rehashed.',historical_exclusions_manifest_sha256=sha256(past_path),
        downstream=dict(per_class_train=5000,total_train=100000,january_per_class=2500,historical_per_class=2500,historical_month_quotas=dict(zip(MONTHS,QUOTAS)),validation_month='202502',validation_rows=4000),
        historical_eligible_per_class_by_month=support,historical_overlap_with_exclusions=0,january_retained_inputs_exact=True,january_clean_source_sha256=sha256(clean_path),january_augmented_source_sha256=sha256(old_aug_path),
        augmentation=dict(selected_rows=int(mask.sum()),mask_sha256=hashlib.sha256(mask.tobytes()).hexdigest(),helper_sha256=sha256(Path(__import__('run_scaled_size_mixture').__file__))),
        summary=artifact_summary(data),artifacts={f.name:sha256(f) for f in [train,out/validation.name]},
        limitations='Continuation has same100k rows but sharedinitialteacher already sawJanuary100k. Historical50k labels adduniqueaccess. June-Dec become trainingexposed; onlyFebruary selection andMarch-May2025/QUIC22evaluation follow.')
    (out/'data_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    archive=HERE/'deadline_temporal_data.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_STORED) as z:
        for f in sorted(out.iterdir()):z.write(f,str(f.relative_to(HERE)))
    print('TEMPORAL_DATA_READY',json.dumps(dict(archive=archive.name,bytes=archive.stat().st_size,sha256=sha256(archive),artifacts=manifest['artifacts'],january_retained_inputs_exact=True)),flush=True)


def self_check():
    pool=dict(y=np.repeat(np.arange(2),7*400),month=np.tile(np.repeat(np.arange(7),400),2))
    indices=sample(pool,42,2,QUOTAS);assert np.array_equal(indices,sample(pool,42,2,QUOTAS)) and len(np.unique(indices))==5000
    for c in range(2):assert [int(((pool['y'][indices]==c)&(pool['month'][indices]==m)).sum()) for m in range(7)]==QUOTAS
    try:sample(dict(y=np.array([0]),month=np.array([0])),42,1,QUOTAS)
    except ValueError:pass
    else:raise AssertionError('Insufficient support accepted')
    print('PASS: exact2500/class monthly quotas, reproducibleunique sampling, insufficient-support rejection')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--self-check',action='store_true');a=p.parse_args();self_check() if a.self_check else main()
