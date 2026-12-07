"""Repeat the fixed seed42 temporal sampling recipe for seeds43/44, one H5 scan."""
import hashlib,json,shutil,zipfile
from pathlib import Path
import numpy as np
import tables
import prepare_deadline_temporal_data as pilot
from prepare_loop_data import HERE,ROOT,SOURCE,SOURCE_SHA,quality,read_selected,artifact_summary,sha256
from run_scaled_size_mixture import mixture

READ=lambda p:json.loads(Path(p).read_text())


def main():
    seeds=[43,44];original=READ(HERE/'data_manifest.json')
    past_path=HERE/'current_runtime_results/temporal_sampling/data_manifest.json';past=READ(past_path)
    assert original['source_sha256_verified_during_preparation'] and original['source_sha256']==past['source_sha256']==SOURCE_SHA
    assert SOURCE.stat().st_size==original['source_bytes']==3544625537
    assert sha256(Path(pilot.__file__))==READ(HERE/'deadline_temporal_data/seed42/data_manifest.json')['prepare_script_sha256']
    pilot.self_check()
    classes,codes=original['classes'],original['codes'];assert len(classes)==len(codes)==20
    assert all(not (HERE/f'deadline_temporal_data/seed{seed}').exists() for seed in seeds)
    excluded=[]
    for item in past['exclusions']:
        path=ROOT/item['path'];assert sha256(path)==item['artifact_sha256']
        with np.load(path,allow_pickle=False) as a:excluded.append(np.concatenate([a[k].astype(np.uint32) for k in item['fields']]))
    excluded=np.unique(np.concatenate(excluded));dates=[];pools={k:[] for k in ['day','row','y','month']}
    mapping=np.full(max(codes)+1,-1,np.int64);mapping[codes]=np.arange(20)
    with tables.open_file(SOURCE,'r') as h5:
        for table in sorted(h5.root.flows._f_iter_nodes(),key=lambda n:n._v_name):
            date=table._v_name.removeprefix('D')
            if date[:6] not in pilot.MONTHS:continue
            di=len(dates);dates.append(date);app,ids=table.col('APP'),table.col('ID')
            candidates=np.flatnonzero(np.isin(app,codes)&~np.isin(ids,excluded));good,_=quality(table.read_coordinates(candidates,field='PPI'));rows=candidates[good]
            for key,value in [('day',np.full(len(rows),di,np.uint16)),('row',rows.astype(np.uint32)),('y',mapping[app[rows]]),('month',np.full(len(rows),pilot.MONTHS.index(date[:6]),np.uint8))]:pools[key].append(value)
            if date.endswith('01') or date.endswith('31'):print('TEMPORAL_CONFIRM_SCAN',date,len(rows),flush=True)
        pool={k:np.concatenate(v) for k,v in pools.items()}
        support={m:np.bincount(pool['y'][pool['month']==i],minlength=20).tolist() for i,m in enumerate(pilot.MONTHS)}
        assert support==past['historical_eligible_per_class_by_month']
        for seed in seeds:
            clean_path=HERE/f'data/train_seed{seed}.npz';assert sha256(clean_path)==original['artifacts'][clean_path.name]
            with np.load(clean_path,allow_pickle=False) as a:clean=dict(a)
            first=np.concatenate([np.flatnonzero(clean['y']==c)[:2500] for c in range(20)])
            january={k:v[first] for k,v in clean.items()};assert np.char.startswith(january['date'],'202501').all()
            selected=pilot.sample(pool,seed,20,pilot.QUOTAS)
            historical=read_selected(h5,dates,{k:pool[k][selected] for k in ['day','row']});historical['y']=pool['y'][selected]
            assert not np.intersect1d(historical['id'],excluded).size
            raw={k:np.concatenate([january[k],historical[k]]) for k in january};order=np.argsort(raw['y'],kind='stable');raw={k:v[order] for k,v in raw.items()}
            assert len(raw['id'])==len(np.unique(raw['id']))==100000 and np.array_equal(np.bincount(raw['y']),[5000]*20)
            assert np.array_equal(raw['app'],np.asarray(codes)[raw['y']]) and quality(raw['X'])[0].all()
            for label in range(20):
                subset=raw['date'][raw['y']==label];assert np.char.startswith(subset,'202501').sum()==2500
                assert [int(np.char.startswith(subset,m).sum()) for m in pilot.MONTHS]==pilot.QUOTAS
            data,mask=mixture(raw)
            old_work=HERE/f'current_runtime_results/scaled_size_mixture/seed{seed}/mix25';old_aug=old_work/clean_path.name
            assert sha256(old_aug)==READ(old_work/'data_manifest.json')['artifacts'][clean_path.name]
            with np.load(old_aug,allow_pickle=False) as old:
                retained=np.char.startswith(data['date'],'202501');assert retained.sum()==50000
                for key in data:assert np.array_equal(data[key][retained],old[key][first]),key
            out=HERE/f'deadline_temporal_data/seed{seed}';out.mkdir(parents=True,exist_ok=False)
            train=out/clean_path.name;np.savez_compressed(train,**data)
            validation=HERE/'data/validation.npz';assert sha256(validation)==original['artifacts'][validation.name];shutil.copyfile(validation,out/validation.name)
            manifest=dict(classes=classes,codes=codes,seed=seed,prepare_script_sha256=sha256(__file__),pilot_prepare_sha256=sha256(pilot.__file__),source_sha256=SOURCE_SHA,source_bytes=SOURCE.stat().st_size,
                source_verification='Reuse previouslyverified H5 SHA256; currentbytes checked; exactmonthlyeligible counts reproduced. H5 not rehashed.',historical_exclusions_manifest_sha256=sha256(past_path),
                downstream=dict(per_class_train=5000,total_train=100000,january_per_class=2500,historical_per_class=2500,historical_month_quotas=dict(zip(pilot.MONTHS,pilot.QUOTAS)),validation_month='202502',validation_rows=4000),
                historical_eligible_per_class_by_month=support,historical_overlap_with_exclusions=0,january_retained_inputs_exact=True,january_clean_source_sha256=sha256(clean_path),january_augmented_source_sha256=sha256(old_aug),
                augmentation=dict(selected_rows=int(mask.sum()),mask_sha256=hashlib.sha256(mask.tobytes()).hexdigest(),helper_sha256=sha256(Path(__import__('run_scaled_size_mixture').__file__))),
                summary=artifact_summary(data),artifacts={f.name:sha256(f) for f in [train,out/validation.name]},limitations=READ(HERE/'deadline_temporal_data/seed42/data_manifest.json')['limitations'])
            (out/'data_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
            archive=HERE/f'deadline_temporal_data_seed{seed}.zip'
            with zipfile.ZipFile(archive,'w',zipfile.ZIP_STORED) as z:
                for f in sorted(out.iterdir()):z.write(f,str(f.relative_to(HERE)))
            print('TEMPORAL_CONFIRM_DATA_READY',json.dumps(dict(seed=seed,archive=archive.name,bytes=archive.stat().st_size,sha256=sha256(archive))),flush=True)


if __name__=='__main__':main()
