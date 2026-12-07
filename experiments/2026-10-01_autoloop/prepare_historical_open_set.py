"""New flow-ID-disjoint October2024 diagnostic; the period itself was exposed."""
import json
from pathlib import Path
import numpy as np
import prepare_open_set as prior
from prepare_monthly_open_set import validate

HERE=Path(__file__).resolve().parent
MONTH='202410'


def exclude_used(data, used):
    keep=~np.isin(data['id'],used)
    return {k:v[keep] for k,v in data.items()}


def main():
    report=HERE/'historical_open_set';report.mkdir(exist_ok=True)
    reference=json.loads((HERE/'evaluation/open_set_manifest.json').read_text())
    source=json.loads((HERE/'data_manifest.json').read_text())
    assert source['source_sha256']==prior.SOURCE_SHA and source['source_sha256_verified_during_preparation']
    assert prior.SOURCE.stat().st_size==source['source_bytes']
    paths={HERE/'data'/name:sha for name,sha in source['artifacts'].items()}
    temporal=json.loads((HERE/'temporal_sampling/data_manifest.json').read_text())
    paths.update({HERE/'temporal_sampling'/name:sha for name,sha in temporal['artifacts'].items()})
    extra=HERE/'rejector_data/january_rejector_train.npz'
    paths[extra]='34afcb804469b51fff4a37eb0ccc7db31cea218873b6ad4eb3223e89aca74e37'
    used=[];exclusions=[]
    for path,sha in paths.items():
        assert prior.pilot_prepare.sha256(path)==sha
        with np.load(path,allow_pickle=False) as a:ids=a['id']
        used.append(ids);exclusions.append(dict(path=str(path.relative_to(HERE)),sha256=sha,rows=len(ids)))
    used=np.unique(np.concatenate(used))
    local=HERE/'current_runtime_results';teacher=json.loads((local/'deadline_teacher_adaptation/summary.json').read_text())
    student=json.loads((local/'deadline_student_distillation/summary.json').read_text())
    candidates=[dict(name=r['config']['name'],checkpoint_sha256=r['record']['checkpoint_sha256'],run_dir=r['run_dir'],
        calibration=r['calibrations']['1000ms']) for r in teacher['training']]
    candidates += [dict(name=r['config']['name'],checkpoint_sha256=r['record']['checkpoint_sha256'],run_dir=r['run_dir'],
        calibration=r['calibration']) for r in student['rows']]
    assert len(candidates)==5
    plan=dict(month=MONTH,known_seed=20261022,outside_seed=20261023,rows_per_group=100000,candidates=candidates,
        exclusions=exclusions,excluded_unique_ids=len(used),source_sha256=prior.SOURCE_SHA,
        prepare_sha256=prior.pilot_prepare.sha256(__file__),
        protocol='Uniformknown/outside samplesafterqualityfilterandexcludingallloopdata,temporaltrainingandJannegativeIDs; frozen5seed42models,1000msinputs,original1000msFebruarycalibration unchanged.',
        limitations=['Octoberwasalreadyusedbyotherpretraining/temporalexperiments; thisisnewID-disjointflowdiagnosis, notanuntouchedperiod.',
            'SameCESNETnetworkanddatasetlabels, reversetemporaltransfer andartificial50/50prevalence.',
            'DifferentflowIDdoesnotguaranteedifferentpacketpattern; reportexactinputoverlapwithdevelopmentinputs separately.',
            'Do notselectmodels,epochs,thresholds orchangeprotocolusingthesefreshpredictions.'])
    pp=report/'plan.json'
    if pp.exists():assert json.loads(pp.read_text())==plan
    else:prior.runner.atomic_json(pp,plan)
    output=report/'cohort.npz';mp=report/'cohort_manifest.json'
    if mp.exists():
        m=json.loads(mp.read_text());assert prior.pilot_prepare.sha256(output)==m['npz_sha256'];print('HISTORICAL_COHORT_READY',m['npz_sha256']);return
    assert not output.exists(),'Unmanifested historical cohort exists'
    all_codes=sorted(map(int,reference['app_names']))
    data,quality=prior.runner.raw_month(prior.SOURCE,MONTH,all_codes)
    data['app']=data['app'].astype(np.int16);data['date']=data['date'].astype('U8')
    data['y']=np.asarray([reference['codes'].index(int(c)) if c in reference['codes'] else -1 for c in data['app']],np.int64)
    validate(data,MONTH,reference['codes']);initial_rows=len(data['id']);data=exclude_used(data,used)
    known=data['y']>=0;groups=[{k:v[mask] for k,v in data.items()} for mask in [known,~known]]
    sampled=[prior.sample(group,100000,seed) for group,seed in zip(groups,[20261022,20261023])]
    result={k:np.concatenate([a[k] for a in sampled]) for k in sampled[0]}
    validate(result,MONTH,reference['codes']);assert not np.intersect1d(result['id'],used).size
    np.savez_compressed(output,**result)
    with np.load(output,allow_pickle=False) as a:assert all(np.array_equal(a[k],v) for k,v in result.items())
    manifest=dict(month=MONTH,rows=200000,classes=reference['classes'],codes=reference['codes'],app_names=reference['app_names'],
        initial_quality_rows=initial_rows,removed_development_rows=initial_rows-len(data['id']),
        candidate_known_rows=int(known.sum()),candidate_outside_rows=int((~known).sum()),quality=quality,
        sampled_app_counts={str(int(c)):int((result['app']==c).sum()) for c in np.unique(result['app'])},
        source_id_overlap_development=0,plan_sha256=prior.pilot_prepare.sha256(pp),
        npz_sha256=prior.pilot_prepare.sha256(output),npz_bytes=output.stat().st_size)
    prior.runner.atomic_json(mp,manifest)
    print('HISTORICAL_COHORT_READY',json.dumps({k:manifest[k] for k in ['initial_quality_rows','removed_development_rows','candidate_known_rows','candidate_outside_rows','npz_sha256','npz_bytes']}),flush=True)


if __name__=='__main__':
    data=dict(id=np.array([4,7,9]),y=np.array([0,-1,1]),date=np.array(['a','b','c']))
    chosen=exclude_used(data,np.array([7,11]));assert chosen['id'].tolist()==[4,9] and chosen['y'].tolist()==[0,1] and chosen['date'].tolist()==['a','c']
    assert data['id'].tolist()==[4,7,9]
    main()
