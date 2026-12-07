"""Prepare the six authorized Q1 fits without running training."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import shutil
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PREV = ROOT/'experiments/2026-11-02_overnight_scaling/retry_20261102'


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def dump(p, value):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')


def copy_verified(source, target, expected=None):
    if expected is not None and sha(source) != expected:
        raise ValueError(f'Source hash differs: {source}')
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if sha(target) != sha(source):raise ValueError(f'Existing target differs: {target}')
    else:
        shutil.copyfile(source, target)


def main():
    from models import make_model
    from campaign import state_digest, load_inputs, canonical_model
    if (HERE/'protocol.json').exists():
        raise FileExistsError('Prepared protocol already exists; do not silently rebuild')
    index=json.loads((PREV/'inputs/index.json').read_text())
    # Byte-identical pool, validation, selection and index retain their provenance.
    for relative in ['inputs/index.json','inputs/selections.npz','inputs/google_only20_pool.npz','inputs/google_only20_validation.npz']:
        expected=index['artifact_sha256'].get(relative)
        copy_verified(PREV/relative,HERE/relative,expected)
    old_init=json.loads((PREV/'initial_states/index.json').read_text())
    cfg=json.loads((ROOT/'experiments/2026-10-30_midterm_restart/config.json').read_text())
    public=ROOT/cfg['pretrained_checkpoint']
    assert sha(public)==cfg['pretrained_sha256']
    initial={};refs={};co='google_only20';jobs=[]
    for seed in [301,302]:
        initial.setdefault(co,{})[str(seed)]={};refs.setdefault(co,{})[str(seed)]={}
        spec=old_init[co][str(seed)]['hybrid_jitter']
        copy_verified(PREV/spec['file'],HERE/spec['file'],spec['file_sha256'])
        for variant in ['teacher','student_ce','student_kd']:
            if variant=='teacher':
                model=make_model(20,variant,seed,pretrained_path=public)
                h=state_digest(model);path=HERE/'initial_states'/f'{h}.pt'
                torch.save({'model':model.state_dict()},path)
                entry=dict(file=str(path.relative_to(HERE)),file_sha256=sha(path),state_sha256=h,
                           public_checkpoint_sha256=cfg['pretrained_sha256'])
            else:
                entry=dict(spec)
            initial[co][str(seed)][variant]=entry;refs[co][str(seed)][variant]=entry['state_sha256']
            job=dict(id=f'google_q1matched5000_{variant}_e500_s{seed}',dataset='google_q1matched5000',
                     cohort=co,variant=variant,seed=seed,max_epochs=500,
                     lr=.0001 if variant=='teacher' else .003,priority=len(jobs)+1,optional=False)
            if variant=='student_kd':job['teacher_job']=f'google_q1matched5000_teacher_e500_s{seed}'
            jobs.append(job)
    dump(HERE/'initial_states/index.json',initial)
    p=dict(created_utc=datetime.now(timezone.utc).isoformat(),purpose='Authorized matched Q1 teacher, CE and online same-view weighted KD comparison',
           authorization='2026-11-02 user approved new A100 up to4h/27CU, no purchases, CE2 when needed, recover/verify/release/report',
           maximum_gpu_seconds=14400,maximum_compute_units=27,train_stop_utc=None,
           deadline_policy='Operator supplies absolute --train-stop-utc after new runtime allocation/rate; includes recovery reserve under4h/27CU',
           new_job_reserve_seconds=60,seeds=[301,302],jobs=jobs,planned_fits=6,core_fits=6,optional_fits=0,
           cohorts={co:index['cohorts'][co]},input_index_sha256=sha(HERE/'inputs/index.json'),initial_refs=refs,
           initial_index_sha256=sha(HERE/'initial_states/index.json'),
           public_pretraining=dict(source=cfg['pretrained_checkpoint'],sha256=cfg['pretrained_sha256'],
                                   initialization='Public weights with a new same-seed20-class head, not prior task-finetuned M2'),
           ce_rerun_reason='Shared external augmentation and a dedicated RNG establish matched CE/KD trajectories; original CE remains historical reference',
           training=dict(device='cuda_A100_only',precision='FP32',tf32=False,batch_size=512,optimizer='AdamW',
                         lr=.003,teacher_lr=.0001,weight_decay=.0001,warmup_epochs=5,eval_every=5,min_epochs=200,patience_epochs=100,
                         class_weighting='Inverse selected-training counts normalized mean1; CE and KL use identical batch sum of weights',
                         alpha=.5,temperature=1.,teacher_bn='public running statistics fixed; affine parameters trainable',
                         checkpoint='February natural macro-F1, then lower unweighted GT CE, then earlier epoch',
                         schedule='warmup5 then cosine to500; same maximum/early-stop rules',
                         initial_seed='seed+10000; teacher head seed+20000',training_seed='seed+30000',
                         augmentation_seed='independent CUDA Generator seed+40000',
                         batch_order='independent CPU Generator(seed*100000+epoch)',
                         augmentation='Shared single raw SIZE integer jitter[-16,16], valid DIR mask; clipped[1,1500]'),
           evaluation=dict(months=['202501','202504','202505'],primary='service-equal-prior macro-F1',
                           selection='February only; April/May already-inspected exploratory evaluation',expected_max_monthly=18),
           execution=dict(purchases=False,new_permissions=False,drive_mount=False,neural_training='A100 only',
                          recovery='All original job ZIPs and operations ZIP with SHA/CRC/checkpoint validation before release'),
           limitations=['Public pretraining is extra teacher information, not a pure structure-only comparison',
                        'Q1-global label curation; February record-disjoint validation is within Q1, not future-month validation',
                        'Only two seeds; April/May were inspected previously; no new blind future month',
                        'Natural F1 checkpoint selection retained although reported primary is equal-prior F1'])
    dump(HERE/'protocol.json',p)
    records=[]
    for job in jobs:
        train,val,meta=load_inputs(job,p);model,init=canonical_model(job,20)
        if len(train['y'])!=61941 or len(val['y'])!=3933:raise ValueError('Unexpected data counts')
        records.append(dict(id=job['id'],parameters=sum(t.numel() for t in model.parameters()),**meta,**init))
    for seed in [301,302]:
        same=[r for r in records if r['id'].endswith(f'_s{seed}')]
        for key in ['training_id_sha256','training_ppi_sha256','training_y_sha256','selection_indices_sha256','validation_sha256']:
            assert len({r[key] for r in same})==1,(seed,key)
        ce=next(r for r in same if '_student_ce_' in r['id']);kd=next(r for r in same if '_student_kd_' in r['id'])
        assert ce['initial_state_sha256']==kd['initial_state_sha256']==old_init[co][str(seed)]['hybrid_jitter']['state_sha256']
    dump(HERE/'preparation_verification.json',dict(passed=True,training_performed=False,records=records,
         source_protocol_sha256=sha(PREV/'protocol.json'),source_index_sha256=sha(PREV/'inputs/index.json'),
         public_checkpoint_sha256=sha(public),checked_utc=datetime.now(timezone.utc).isoformat()))
    refresh_manifest()
    print(json.dumps(dict(prepared=True,jobs=len(jobs),files=len(json.loads((HERE/'input_hashes.json').read_text())),
                         protocol_sha256=sha(HERE/'protocol.json'),training_performed=False)))


def refresh_manifest():
    paths=[HERE/n for n in ['campaign.py','models.py','student_base.py','protocol.json','preparation_verification.json']]
    paths += sorted((HERE/'inputs').glob('*'))+sorted((HERE/'initial_states').glob('*'))
    dump(HERE/'input_hashes.json',{str(p.relative_to(HERE)):sha(p) for p in paths if p.is_file()})


if __name__=='__main__':main()
