"""Freeze existing IDs and labels; attach full-flow statistics by source ID."""
from pathlib import Path
import hashlib,json,sys,zipfile
import numpy as np
import torch
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
OLD=ROOT/'experiments/2026-10-30_midterm_restart';DIAG=ROOT/'experiments/2026-11-01_flow_diagnosis'
sys.path.insert(0,str(OLD))
from data import read_split,load_config,digest,exact_keys,contains
from models import statistics,make_model as old_model,state_digest
from student_variants import make_model,VARIANTS
COHORTS=['google_only20','non_google13','google_included20']
SEEDS=list(range(201,206));STATS_COLUMNS=list(range(21,26))+list(range(35,67))
def dump(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def ppi_stats(x):
    a=statistics(x)[0].astype('float32')
    a[:,:4]/=30
    a[:,4:10]=np.log1p(a[:,4:10])/np.log1p(45000)
    a[:,10:]=np.log1p(a[:,10:])/np.log1p(1950000)
    return a
def transform_full(a):
    a=a.copy().astype('float32')
    a[:,:3]=np.log1p(a[:,:3]) # standardize with each January training split below
    return a
def main():
    cfg=load_config();meta=np.load(DIAG/'meta.npy',mmap_mode='r');feat=np.load(DIAG/'features.npy',mmap_mode='r')
    order=np.argsort(meta['id']);sid=meta['id'][order]
    def attach(d):
        j=np.searchsorted(sid,d['id']);assert np.array_equal(sid[j],d['id'])
        ii=order[j];a=transform_full(feat[ii][:,STATS_COLUMNS]);assert np.isfinite(a).all()
        return dict(X=d['X'],y=d['y'],id=d['id'],ppi_stats=ppi_stats(d['X']),full_stats=a)
    out=HERE/'inputs';out.mkdir(exist_ok=True);checks=[];sources={};baseline_refs={};val_changes={}
    for co in COHORTS:
        va=read_split(co,'validation')
        union=np.unique(np.concatenate([exact_keys(read_split(co,f'main_seed{s}',200)['X'])for s in SEEDS]))
        hit=contains(exact_keys(va['X']),union)
        val_changes[co]=dict(original_rows=len(hit),removed_rows=int(hit.sum()),removed_ids=va['id'][hit].tolist(),retained_rows=int((~hit).sum()),reason='Exclude exact PPI matches to any of the five fixed training sets before selecting new checkpoints.')
        va={k:v[~hit]for k,v in va.items()};np.savez_compressed(out/f'{co}_validation.npz',**attach(va))
        same=ROOT/'experiments/2026-10-31_same_month_evaluation';same=same if co=='google_only20'else same/co
        pr=json.loads((same/'protocol.json').read_text());ver=json.loads((ROOT/pr['training_verification']).read_text())
        baseline_refs[co]=[r for r in ver['records']if r['model']in['M2','M3','M5']]
        for seed in SEEDS:
            tr=read_split(co,f'main_seed{seed}',200);d=attach(tr)
            assert len(np.intersect1d(tr['id'],va['id']))==0
            assert len(np.intersect1d(exact_keys(tr['X']),exact_keys(va['X'])))==0
            r=next(r for r in ver['records']if(r['model'],r['seed'])==('M5',seed))
            cp=ROOT/r['checkpoint'];teacher=cp.parent/'teacher_logits.npz'
            t=dict(np.load(teacher));assert np.array_equal(t['id'],tr['id'])
            d['teacher_logits']=t['logits'];np.savez_compressed(out/f'{co}_s{seed}.npz',**d)
            sources[str(teacher.relative_to(ROOT))]=digest(teacher)
            old=old_model('M3',len(cfg['cohorts'][co]['classes']),seed,cfg)
            new=make_model(len(cfg['cohorts'][co]['classes']),'baseline',seed)
            assert state_digest(old)==state_digest(new)
            old.eval();new.eval();x=torch.tensor(tr['X'][:9],dtype=torch.float32)
            with torch.inference_mode():assert torch.equal(old(x),new(x))
            m=next(r for r in ver['records']if(r['model'],r['seed'])==('M3',seed))
            metrics=json.loads((ROOT/m['metrics_path']).read_text())
            assert metrics['initial_state_sha256']==state_digest(new)
            checks.append(dict(cohort=co,seed=seed,initial_state_equal=True,forward_equal=True,
                 initial_state_sha256=state_digest(new),train_rows=len(tr['id']),validation_rows=len(va['id'])))
    names=json.loads((DIAG/'manifest.json').read_text())['features']
    p=dict(created_utc=__import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat(),
        purpose='Post-hoc controlled student improvements after PPI inspection; not an untouched confirmation study.',
        cohorts={co:cfg['cohorts'][co]for co in COHORTS},seeds=SEEDS,budget=200,
        variants={v:dict(epochs=150 if v=='long150'else 50,parameters_20=sum(p.numel()for p in make_model(20,v,201).parameters()))for v in VARIANTS},
        intervention_notes=dict(baseline='Exact M3 architecture/initialization, freshly fitted in same runtime.',long150='Training budget and cosine horizon increased together; no claim that epochs alone are causal.',size_embedding='Replace SIZE/1500 scalar with learned 8D byte embedding; changes capacity too.',rf19='Dilation1,3,5 gives receptive field19, same parameter values/count as baseline; sparse support differs.',position_pool='Masked means of absolute positions1-10,11-20,21-30; larger classifier.',ppi_stats='Baseline +16-dimensional PPI summary ->16-unit ReLU branch; no extra observed packets.',full_stats='Baseline +5 full-flow scalars and4x8 normalized histograms ->16-unit ReLU branch. Requires completed exported flow.',pair_relations='Same-direction adjacent size sum/difference/ratio/validity channels; original SIZE retained.',phase_direction='Early/late x forward/reverse summaries,20values->16-unit branch.',long_gap='Length and early/late gap counts/positions,maxima,15values->16-unit branch.'),
        training=dict(device='cuda_only',precision='FP32',tf32=False,optimizer='AdamW',lr=.003,weight_decay=.0001,batch_size=128,warmup_epochs=5,schedule='linear warmup then cosine to zero',epochs_early_stop=False,checkpoint='Feb natural Macro-F1, lower GT-CE, earlier epoch',shuffle='seed*100000+zero_based_epoch',seed_initialization='seed+10000'),
        kd_followup=dict(rule='Per cohort select best mean February Macro-F1 among 50-epoch PPI-only interventions excluding baseline, then fit that architecture with corresponding frozen M2 teacher logits. Do not use test results for selection.',alpha=.5,T=1,epochs=50,additional_fits=15),
        planned_fits=165,full_feature_columns=STATS_COLUMNS,full_feature_names=[names[k]for k in STATS_COLUMNS],
        full_scaling='log1p first3 scalars; mean/std fitted only to each January training split; zero std replaced1; histograms already flow-normalized',
        ppi_scaling='16 original M0 PPI summaries; counts/30; log1p size stats/log1p45000; log1p IPT stats/log1p1950000',
        evaluation='Exactly the existing nonoverlap ID sets in flow_diagnosis/evaluation_joins for January,April,May. Report natural and equal-class-prior Macro-F1, paired seed differences, train fit, service/motif breakdown.',
        limits=['All evaluation months and motifs already inspected; new independent temporal confirmation remains.','No new teacher fits, no LR/grid search. Improvements are under a shared recipe, not globally optimal architectures.','Five seeds share evaluation rows; seeds quantify fit variability, not independent datasets.','No domain/SNI/service-specific motif labels used as input.','Full statistics imply additional observation latency; CPU inference latency alone does not include collection time.'],
        baseline_references=baseline_refs,teacher_logit_sources=sources,preflight_checks=checks,validation_overlap_correction=val_changes,
        legacy_teacher_limitation='Frozen M2 teacher selection used original validation, including4 exact PPI matches in non_google13. Teacher is not retrained; report KD as matched legacy-teacher follow-up.',
        maximum_gpu_training_seconds=3600)
    dump(HERE/'protocol.json',p)
    files=list(out.glob('*.npz'))+[HERE/'protocol.json',HERE/'student_variants.py',HERE/'campaign.py']
    hashes={str(f.relative_to(HERE)):digest(f)for f in files};dump(HERE/'input_hashes.json',hashes)
    with zipfile.ZipFile(HERE/'input_bundle.zip','w',zipfile.ZIP_DEFLATED)as z:
        for f in files+[HERE/'input_hashes.json']:z.write(f,str(f.relative_to(HERE)))
    dump(HERE/'bundle_manifest.json',dict(bytes=(HERE/'input_bundle.zip').stat().st_size,sha256=digest(HERE/'input_bundle.zip'),files=len(files)+1))
    print(json.dumps(dict(bundle=json.loads((HERE/'bundle_manifest.json').read_text()),baseline_checks=len(checks))))
if __name__=='__main__':main()
