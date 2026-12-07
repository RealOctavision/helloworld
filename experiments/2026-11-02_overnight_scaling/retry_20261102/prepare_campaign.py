"""Freeze the bounded overnight queue and explicit portable initial weights."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib, json, shutil, sys
import torch

HERE=Path(__file__).resolve().parent
PREV=HERE.parent/'2026-11-02_student_followup'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def state_sha(model):
    h=hashlib.sha256()
    for n,t in sorted(model.state_dict().items()):
        h.update(n.encode());h.update(str((t.dtype,tuple(t.shape))).encode());h.update(t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()
def main():
    assert not (HERE/'protocol.json').exists(), 'Frozen protocol already exists'
    for n in ['followup_models.py','prefix_stats.py']:
        target=HERE/n
        if target.exists():assert sha(target)==sha(PREV/n)
        else:shutil.copyfile(PREV/n,target)
    from followup_models import make_model
    index=json.loads((HERE/'inputs/index.json').read_text())
    old=json.loads((PREV/'protocol.json').read_text())
    jobs=[];seeds=[301,302]
    def group(dataset,variants,max_epochs=500,optional=False):
        co=index['datasets'][dataset]['cohort']
        for v in variants:
            for seed in seeds:
                jobs.append(dict(id=f'{dataset}_{v}_e{max_epochs}_s{seed}',dataset=dataset,
                    cohort=co,variant=v,seed=seed,max_epochs=max_epochs,
                    priority=len(jobs)+1,optional=optional))
    for d in ['google_jan200','google_jan5000','google_jan20000',
              'google_q1matched5000','google_jan1000']:
        group(d,['baseline','wide4','hybrid_jitter'])
    group('google_jan200',['hybrid'])
    group('google_jan5000',['hybrid','prefix_fullstats'])
    group('nongoogle_jan5000',['baseline','hybrid_jitter'])
    group('mixed_jan5000',['baseline','hybrid_jitter'])
    group('google_jan5000',['hybrid','hybrid_jitter'],1000,True)
    assert len(jobs)==48 and len({j['id'] for j in jobs})==48
    initial_dir=HERE/'initial_states';initial_dir.mkdir(exist_ok=True)
    init={};refs={};dedup={}
    for j in jobs:
        co,s,v=j['cohort'],str(j['seed']),j['variant']
        init.setdefault(co,{}).setdefault(s,{})
        refs.setdefault(co,{}).setdefault(s,{})
        if v in init[co][s]:continue
        classes=len(old['cohorts'][co]['classes'])
        m=make_model(classes,v,int(s));h=state_sha(m)
        if h not in dedup:
            path=initial_dir/f'{h}.pt';torch.save({'model':m.state_dict()},path)
            dedup[h]=dict(file=str(path.relative_to(HERE)),file_sha256=sha(path),state_sha256=h)
        init[co][s][v]=dedup[h];refs[co][s][v]=h
    dump(initial_dir/'index.json',init)
    p=dict(created_utc=datetime.now(timezone.utc).isoformat(),
        purpose='User-authorized seven-hour scaling exploration; original campaigns preserved.',
        user_start_utc='2026-11-01T17:27:32Z',user_deadline_utc='2026-11-02T00:27:32Z',
        train_stop_utc='2026-11-01T23:40:00Z',recovery_reserve_seconds=180,
        seeds=seeds,jobs=jobs,planned_fits=len(jobs),core_fits=44,optional_fits=4,
        cohorts=old['cohorts'],input_index_sha256=sha(HERE/'inputs/index.json'),
        initial_refs=refs,initial_index_sha256=sha(initial_dir/'index.json'),
        training=dict(device='cuda_only',precision='FP32',tf32=False,batch_size=512,
            optimizer='AdamW',lr=.003,weight_decay=.0001,warmup_epochs=5,
            eval_every=5,min_epochs=200,patience_epochs=100,
            class_weighting='Inverse selected-training class frequency, normalized to mean 1; weighted cross entropy on every new run.',
            checkpoint='February unweighted natural macro-F1, lower unweighted ground-truth CE, earlier evaluated epoch',
            schedule='Linear warmup then cosine to each job maximum; early stopping preserves original horizon.',
            milestones=[50,150,300,500,1000],
            early_stopping='At least200epochs, then100epochs without strict February natural macro-F1 improvement; checkpoint ties still use lower unweighted GT CE and earlier evaluated epoch.',
            initial_seed='seed+10000',training_seed='seed+30000'),
        execution=dict(queue='Fixed ordered priority; run only while measured ETA fits absolute time budget. Unstarted/partial jobs stay explicit.',
            timing='Check hard absolute training deadline during optimization, save current state and archives before exit.',
            devices='A100 neural training only; local MPS evaluation and CPU inference cost after recovery.',
            purchases=False,new_permissions=False,drive_mount=False),
        evaluation=dict(months=['202501','202504','202505'],
            population='Same prior source IDs and exact canonical non-overlap query sets. No new test-driven job selection.',
            primary='service-equal-prior macro-F1 with natural macro-F1, accuracy, per-class support/precision/recall/F1 retained',
            selection='February only; already-inspected months are exploratory rather than blind confirmation.',
            expected_max_monthly=144),
        limitations=[
            'Caps are min(cap, available unique eligible flows) for each class, never a claim of equal5000/20000-per-class.',
            'All new comparisons share batch512 and inverse-frequency CE. Original batch128 unweighted results are historical references, not pure data-size controls.',
            'New January200 reference uses the same curation, seeds, weighting, batch and500epoch horizon as larger January datasets.',
            'January budgets are nested within seed. Q1 matched uses exactly the January5000 per-class counts to assess month composition separately.',
            'Q1 train includes January-February-March excluding all fixed heldout IDs and canonical PPI, including February validation. No April/May train.',
            'Evaluation inputs are used solely for overlap exclusion; this is not an untouched prospective data collection.',
            'Two seeds give limited uncertainty estimation. Time-limited pending jobs are not completed results.',
            'Milestone weights from one schedule are learning trajectories, not independently optimized short-horizon runs.',
            'Only first30 ordered PPI exist. Prefix statistics do not add later packets.',
            'New teacher training, M0 tree fitting, FLOWSTATS expansion, new purchases or new external permissions are outside this queue.'
        ])
    dump(HERE/'protocol.json',p)
    print(json.dumps(dict(jobs=len(jobs),initial_states=len(dedup),protocol_sha256=sha(HERE/'protocol.json'))))
if __name__=='__main__':main()
