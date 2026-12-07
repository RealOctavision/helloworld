"""Frozen-checkpoint CE/KL gradient probes on existing February validation only.

No optimizer, no model updates, no future evaluation data. Saves protocol and
sample IDs before inference. Original inputs and checkpoints remain unchanged.
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import csv
import hashlib
import json
import math
import time

import numpy as np
import torch
from torch.nn import functional as F

from models import Teacher, augment, make_student

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
Q1 = HERE.parent/'2026-11-02_q1_teacher_kd'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+'\n')
    temporary.replace(path)


def csv_write(path, rows):
    if not rows:
        return
    with path.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def state_hash(model):
    h=hashlib.sha256()
    for key,tensor in sorted(model.state_dict().items()):
        h.update(key.encode());h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def relations(ce, kl):
    ce,kl=np.asarray(ce,dtype=np.float64),np.asarray(kl,dtype=np.float64)
    a,b=float(np.linalg.norm(ce)),float(np.linalg.norm(kl))
    combined=.5*(ce+kl)
    cn=float(np.linalg.norm(combined))
    return dict(ce_grad_norm=a,kl_grad_norm=b,
                kl_ce_norm_ratio=b/a if a>1e-12 else None,
                cosine=float(np.dot(ce,kl)/(a*b)) if a*b>1e-24 else None,
                combined_grad_norm=cn,
                combined_ce_cosine=float(np.dot(combined,ce)/(cn*a)) if cn*a>1e-24 else None)


@torch.inference_mode()
def logits_for(model, x):
    return torch.cat([model(x[i:i+64]) for i in range(0,len(x),64)])


def parameter_slices(model):
    offset=0;groups={'all':[],'embedding':[],'first_conv':[],'later_conv':[],'head':[]}
    names=[]
    for name,p in model.named_parameters():
        indices=np.arange(offset,offset+p.numel());offset+=p.numel()
        group=('embedding' if name.startswith('size_embedding') else
               'first_conv' if name.startswith('blocks.0') else
               'later_conv' if name.startswith('blocks.') else 'head')
        groups[group].append(indices);groups['all'].append(indices)
        names.append(dict(name=name,shape=list(p.shape),elements=p.numel(),group=group))
    return {g:np.concatenate(parts) for g,parts in groups.items()},names


def collect(seed, variant, view, x, y, ids, teacher_logits, class_names, counts, output, deadline):
    path=Q1/f'recovered/google_q1matched5000_student_{variant}_e500_s{seed}/best.pt'
    cp=torch.load(path,map_location='cpu',weights_only=True)
    model=make_student(20,seed).eval();model.load_state_dict(cp['model'],strict=True)
    before=state_hash(model);params=tuple(model.parameters());groups,names=parameter_slices(model)
    npar=sum(p.numel() for p in params)
    ce_matrix=np.empty((len(x),npar),dtype=np.float32);kl_matrix=np.empty_like(ce_matrix)
    rows=[]
    tq=F.softmax(teacher_logits,dim=1)
    for i in range(len(x)):
        if time.time()>=deadline:
            raise TimeoutError('Bounded gradient diagnostic deadline')
        logits=model(x[i:i+1]);target=torch.tensor([int(y[i])])
        ce=F.cross_entropy(logits,target)
        kl=F.kl_div(F.log_softmax(logits,dim=1),tq[i:i+1],reduction='batchmean')
        cg=torch.autograd.grad(ce,params,retain_graph=True)
        kg=torch.autograd.grad(kl,params)
        a=torch.cat([g.reshape(-1) for g in cg]).detach().numpy()
        b=torch.cat([g.reshape(-1) for g in kg]).detach().numpy()
        if not np.isfinite(a).all() or not np.isfinite(b).all():
            raise FloatingPointError(f'Nonfinite gradients: {seed}/{variant}/{view}/{i}')
        ce_matrix[i],kl_matrix[i]=a,b
        p=logits.detach().softmax(1)[0];q=tq[i]
        tc,sc=int(q.argmax())==int(y[i]),int(p.argmax())==int(y[i])
        group=('teacher_correct' if tc else 'teacher_wrong')+'__'+('student_correct' if sc else 'student_wrong')
        row=dict(seed=seed,student=variant,view=view,id=int(ids[i]),class_index=int(y[i]),
                 service=class_names[int(y[i])],correctness_group=group,
                 teacher_correct=tc,student_correct=sc,teacher_pred=int(q.argmax()),student_pred=int(p.argmax()),
                 teacher_true_prob=float(q[int(y[i])]),teacher_confidence=float(q.max()),
                 teacher_entropy=float(-(q*q.clamp_min(1e-30).log()).sum()),
                 student_true_prob=float(p[int(y[i])]),student_confidence=float(p.max()),
                 student_entropy=float(-(p*p.clamp_min(1e-30).log()).sum()),
                 ce_loss=float(ce.detach()),kl_loss=float(kl.detach()),
                 **relations(a,b))
        for g in ['embedding','first_conv','later_conv','head']:
            rel=relations(a[groups[g]],b[groups[g]])
            row.update({g+'_'+k:rel[k] for k in ['ce_grad_norm','kl_grad_norm','kl_ce_norm_ratio','cosine']})
        # T=1 logit derivatives, before the shared student Jacobian.
        logit_ce=p.numpy().copy();logit_ce[int(y[i])]-=1
        logit_kl=(p-q).numpy()
        row['logit_ce_kl_cosine']=relations(logit_ce,logit_kl)['cosine']
        rows.append(row)
    assert before==state_hash(model), 'Read-only gradient diagnostic changed model state'
    stem=f's{seed}_{variant}_{view}'
    csv_write(output/(stem+'_per_example.csv'),rows)
    # Preserve signed gradients so gamma/group summaries can be recomputed without backward.
    np.savez_compressed(output/(stem+'_gradients.npz'),id=ids,y=y,ce=ce_matrix,kl=kl_matrix)
    dump(output/(stem+'_parameter_layout.json'),names)
    aggregates=[]
    masks={'all':np.ones(len(y),bool)}
    for group in sorted({r['correctness_group'] for r in rows}):
        masks[group]=np.array([r['correctness_group']==group for r in rows])
    for c,name in enumerate(class_names):
        masks['class:'+name]=y==c
    for start in range(0,len(y),32):
        mask=np.zeros(len(y),bool);mask[start:start+32]=True;masks[f'batch:{start//32:02d}']=mask
    probe_counts=np.bincount(y,minlength=20)
    for name,mask in masks.items():
        for gamma in [1.,.5]:
            for prior in ['actual_probe_batch','training_count_poststratified']:
                # The latter is a diagnostic weighted validation objective, not a
                # replay of historical random minibatches or their expectation.
                w=counts[y].astype(np.float64)**(-gamma)
                if prior=='training_count_poststratified':
                    w*=counts[y]/probe_counts[y]
                w=w[mask];w/=w.sum()
                a=w@ce_matrix[mask];b=w@kl_matrix[mask]
                rel=relations(a,b)
                aggregates.append(dict(seed=seed,student=variant,view=view,group=name,n=int(mask.sum()),
                                       gamma=gamma,prior=prior,**rel))
    csv_write(output/(stem+'_aggregate.csv'),aggregates)
    return rows,aggregates


def summarise(rows, aggregates):
    summaries=[]
    for seed in [301,302]:
        for student in ['ce','kd']:
            for view in ['clean','fixed_jitter']:
                base=[r for r in rows if (r['seed'],r['student'],r['view'])==(seed,student,view)]
                for group in ['all']+sorted({r['correctness_group'] for r in base}):
                    subset=base if group=='all' else [r for r in base if r['correctness_group']==group]
                    if not subset:continue
                    def stats(key):
                        values=[r[key] for r in subset if r[key] is not None]
                        return dict(mean=float(np.mean(values)),median=float(np.median(values)),
                                    p10=float(np.quantile(values,.1)),p90=float(np.quantile(values,.9))) if values else None
                    cs=[r['cosine'] for r in subset if r['cosine'] is not None]
                    summaries.append(dict(seed=seed,student=student,view=view,group=group,n=len(subset),
                        teacher_accuracy=float(np.mean([r['teacher_correct'] for r in subset])),
                        student_accuracy=float(np.mean([r['student_correct'] for r in subset])),
                        teacher_entropy_mean=float(np.mean([r['teacher_entropy'] for r in subset])),
                        teacher_confidence_mean=float(np.mean([r['teacher_confidence'] for r in subset])),
                        ce_loss_mean=float(np.mean([r['ce_loss'] for r in subset])),
                        kl_loss_mean=float(np.mean([r['kl_loss'] for r in subset])),
                        kl_ce_norm_ratio=stats('kl_ce_norm_ratio'),cosine=stats('cosine'),
                        negative_cosine_fraction=float(np.mean(np.array(cs)<0)) if cs else None,
                        zero_ce_gradient=sum(r['ce_grad_norm']<=1e-12 for r in subset)))
    return summaries


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,default=HERE/'gradient')
    parser.add_argument('--seconds',type=int,default=840);args=parser.parse_args()
    out=args.output.resolve()
    if out.exists():raise FileExistsError('Preserve existing gradient diagnostic')
    out.mkdir(parents=True)
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    source=Q1/'inputs/google_only20_validation.npz'
    data=dict(np.load(source,allow_pickle=False))
    cp_paths=[Q1/f'recovered/google_q1matched5000_{v}_e500_s{s}/best.pt'
              for s in [301,302] for v in ['teacher','student_ce','student_kd']]
    reference=json.loads((Q1/'recovered/google_q1matched5000_student_kd_e500_s301/metrics.json').read_text())
    classes=reference['classes'];counts=np.array(reference['training_class_counts'])
    rng=np.random.default_rng(20261105)
    per_class=[rng.choice(np.flatnonzero(data['y']==c),20,replace=False) for c in range(20)]
    selected=np.concatenate(per_class);rng.shuffle(selected)
    jitter_indices=np.concatenate([indices[:4] for indices in per_class]);rng.shuffle(jitter_indices)
    protocol=dict(created_utc=datetime.now(timezone.utc).isoformat(),scope='Existing February validation only; no optimization or future evaluation',
        sample_seed=20261105,per_class=20,clean_n=400,jitter_per_class=4,jitter_n=80,
        source=str(source.relative_to(ROOT)),source_sha256=sha(source),
        classes=classes,training_class_counts=counts.tolist(),
        clean_indices=selected.tolist(),clean_ids=data['id'][selected].tolist(),
        jitter_indices=jitter_indices.tolist(),jitter_ids=data['id'][jitter_indices].tolist(),
        checkpoints={str(p.relative_to(ROOT)):sha(p) for p in cp_paths},
        source_hashes={p.name:sha(p) for p in [Path(__file__),HERE/'models.py']},
        alpha=.5,temperature=1.,gammas=[1.,.5],nnpack_enabled=False,cpu_threads=2,
        gradient_space='All 32956 student parameters; unweighted per-example CE/KL gradients; gamma changes only aggregate weighting',
        fixed_jitter_seed=20261105+40000,max_seconds=args.seconds,
        limitations=['Conditional checkpoint diagnostic, not training-time gradient trajectory or causal intervention.',
                    'Stratified validation probe is not natural traffic or training prevalence.',
                    'Poststratified objective reweights these validation rows by known training counts; not a historical minibatch replay.',
                    'KL value and gradient magnitude do not establish its effect on generalization.'])
    dump(out/'protocol.json',protocol)  # Freeze scope/IDs before model forward/backward.
    started=time.time();deadline=started+args.seconds
    all_rows=[];all_aggregates=[]
    with torch.backends.nnpack.flags(enabled=False):
        for seed in [301,302]:
            teacher_cp=torch.load(Q1/f'recovered/google_q1matched5000_teacher_e500_s{seed}/best.pt',map_location='cpu',weights_only=True)
            assert teacher_cp['meta']['classes']==classes
            teacher=Teacher(20).eval().requires_grad_(False);teacher.load_state_dict(teacher_cp['model'],strict=True)
            tbefore=state_hash(teacher)
            for view,indices in [('clean',selected),('fixed_jitter',jitter_indices)]:
                x=torch.tensor(data['X'][indices]);y=data['y'][indices];ids=data['id'][indices]
                if view=='fixed_jitter':x=augment(x,torch.Generator().manual_seed(protocol['fixed_jitter_seed']))
                tl=logits_for(teacher,x)
                if not torch.isfinite(tl).all():raise FloatingPointError('Nonfinite teacher logits')
                for variant in ['ce','kd']:
                    rows,aggregates=collect(seed,variant,view,x,y,ids,tl,classes,counts,out,deadline)
                    all_rows.extend(rows);all_aggregates.extend(aggregates)
                    dump(out/'progress.json',dict(completed_conditions=len(all_rows)//400,
                         last_condition=[seed,variant,view],per_example_records=len(all_rows),elapsed_seconds=time.time()-started))
                    print(json.dumps(dict(seed=seed,student=variant,view=view,n=len(rows),elapsed_seconds=time.time()-started)),flush=True)
            assert tbefore==state_hash(teacher)
    csv_write(out/'per_example.csv',all_rows);csv_write(out/'aggregate.csv',all_aggregates)
    result=dict(completed=True,optimizer_steps=0,model_states_unchanged=True,
        protocol_sha256=sha(out/'protocol.json'),per_example_records=len(all_rows),
        aggregate_records=len(all_aggregates),elapsed_seconds=time.time()-started,
        summaries=summarise(all_rows,all_aggregates),limitations=protocol['limitations'])
    dump(out/'summary.json',result)
    print(json.dumps({k:v for k,v in result.items() if k!='summaries'},indent=2))


if __name__=='__main__':main()
