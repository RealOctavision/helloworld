"""Paired confirmation, including reusable common exposure masks and same-site S sampling weights."""
import argparse
import json
import os
import sys
import time
from collections import defaultdict

import numpy as np
import torch
from sklearn.metrics import f1_score

from shared import HERE,DATA,Q1,ROOT,SEEDS,RESEARCH,replay,array_hash,metrics,save_csv,save_json,setup
from selection import MONTHS,TEACHER_PARAMS,pop_path,timestamp
from serve_compact import load as load_compact

OUT=HERE/"results"
NAMES=replay.read(Q1/"data.json")["classes"]
BASELINES=("teacher","prefix3","prefix2_q1","cnn33")
COUNTS={"teacher":TEACHER_PARAMS,"prefix3":443528,"prefix2_q1":227592,"cnn33":32956}
EXPOSURE=("raw","keep_mixed","keep_union")


def checked_lock():
    lock=replay.read(HERE/"confirm_lock.json")
    for name,sha in lock["code"].items():
        assert replay.sha(HERE/name)==sha,name
    return lock


def population(month):
    lock=checked_lock()
    source=pop_path(month)
    assert replay.sha(source)==lock['inputs'][month]['sha256']
    with np.load(source) as z:
        x,y,ids=z["X"],z["y"],z["id"]
        weight=z["weight"] if month=="S_May" else np.ones(len(ids))
        day=z["day"] if month=="S_May" else None
    if day is None:
        sys.path.insert(0,str(RESEARCH/"evaluation"))
        from readout import full_meta
        full=full_meta(month)
        np.testing.assert_array_equal(full["id"][full["common"]],ids)
        day=full["day"][full["common"]]
    ready=replay.read(HERE/"audit/ready.json")['populations'][month]
    afile=HERE/"audit"/f"{month}.npz"
    assert ready['input_sha256']==lock['inputs'][month]['sha256'] and replay.sha(afile)==ready['mask_sha256']
    with np.load(afile) as z:
        np.testing.assert_array_equal(z['id'],ids)
        np.testing.assert_array_equal(z['y'],y)
        masks={k:z[k] for k in EXPOSURE[1:]}
    masks['raw']=np.ones(len(ids),dtype=bool)
    if month!='S_May':
        tpath=HERE.parent/'temporal_labels/data'/f'common_{month}_mask.npz'
        with np.load(tpath) as z:
            np.testing.assert_array_equal(z['id'],ids)
            np.testing.assert_array_equal(z['y'],y)
            masks['keep_union_same_utc_month']=masks['keep_union']&~z['cross']
            assert np.array_equal(masks['keep_union_same_utc_month'],masks['keep_union']&z['strict'])

    return dict(X=x,y=y,id=ids,weight=weight,day=day,masks=masks)


def baseline_model(arm,seed):
    if arm=="teacher": return replay.Teacher("mixed20",seed)
    if arm=="prefix2_q1": return replay.student("mixed20",seed,"prefix2").eval()
    return replay.Student("mixed20",seed,arm).model.eval()


@torch.inference_mode()
def predict(model,x):
    if hasattr(model,'prob'):
        out=np.concatenate([model.predict(x[i:i+256]) for i in range(0,len(x),256)])
    else:
        out=replay.infer(model,x,batch=128).argmax(1)
    assert out.shape==(len(x),) and out.min()>=0 and out.max()<20
    return out.astype('u1')


def references(month,seed,d):
    x,y,ids=d['X'],d['y'],d['id']
    if month!='S_May':
        r=DATA/'confirmation'/f'{month}_reference_{seed}.npz'
        c=Q1/'readout'/f'{month}_{seed}.npz'
        a,b=replay.read(r.with_suffix('.json')),replay.read(c.with_suffix('.json'))
        assert replay.sha(r)==a['prediction_sha256'] and replay.sha(c)==b['predictions_sha256']
        assert a['source_sha256']==b['source_sha256']==replay.sha(pop_path(month))
        with np.load(r) as z,np.load(c) as q:
            for bank in (z,q):
                np.testing.assert_array_equal(bank['id'],ids)
                np.testing.assert_array_equal(bank['y'],y)
            pred={a:z[a].astype('u1') for a in ('teacher','prefix3','cnn33')}
            pred['prefix2_q1']=q['prefix2'].astype('u1')
    else:
        kd=HERE.parent/'kd/results'
        archive=kd/f'S_May_s{seed}.npz'
        receipt=kd/'receipt.json'
        if archive.is_file() and receipt.is_file():
            assert replay.sha(archive)==replay.read(receipt)['predictions_sha256'][archive.name]
            with np.load(archive) as z:
                np.testing.assert_array_equal(z['id'],ids)
                np.testing.assert_array_equal(z['y'],y)
                pred=dict(teacher=z['teacher'],prefix3=z['archive'])
        else:
            pred={a:predict(baseline_model(a,seed),x) for a in ('teacher','prefix3')}
        for a in ('cnn33','prefix2_q1'): pred[a]=predict(baseline_model(a,seed),x)
    probe=np.sort(np.concatenate([np.flatnonzero(y==i)[:3] for i in range(20)]))
    for a,v in pred.items():
        np.testing.assert_array_equal(predict(baseline_model(a,seed),x[probe]),v[probe],err_msg=a)
    return pred


def signatures(lock,seed):
    bykey=defaultdict(list)
    for label,row in lock['arms'].items():
        s=row['seeds'][str(seed)]
        key=(s['sha256'],s.get('scale',1),s.get('backbone_sha256',None))
        bykey[key].append(label)
    return bykey


def files(month,seed):
    dest=OUT/f"{month}_s{seed}.npz"
    return dest,dest.with_suffix('.json')


def partial_path(folder,month,seed,sha,scale):
    return folder/f'{month}_{seed}_{sha}_{int(100*scale)}.npy'


def store_partial(path,v,month,lock,backhash):
    tmp=path.with_suffix('.tmp')
    with tmp.open('wb') as o: np.save(o,v)
    os.replace(tmp,path)
    save_json(path.with_suffix('.json'),dict(sha256=replay.sha(path),lock_sha256=replay.sha(HERE/'confirm_lock.json'),
                        input_sha256=lock['inputs'][month]['sha256'],backbone_sha256=backhash))


@torch.inference_mode()
def shared_predictions(month,seed,d,lock,scratch):
    for kind in ('residual','tiny'):
        pending={}
        for (sha,scale,back),aliases in signatures(lock,seed).items():
            arm=aliases[0]
            if not lock['arms'][arm]['family'].startswith(kind+'_'): continue
            path=partial_path(scratch,month,seed,sha,scale)
            if path.with_suffix('.json').exists(): continue
            pending[arm]=(load_compact(seed,arm),path,back)
        if not pending: continue
        if kind=='residual':
            assert len({back for _,_,back in pending.values()})==1
        src=next(iter(pending.values()))[0]
        x=d['X']
        labels={arm:np.empty(len(x),'u1') for arm in pending}
        for i in range(0,len(x),128):
            b=torch.as_tensor(x[i:i+128],dtype=torch.float32)
            if kind=='residual':
                f=src.extract(b)
                inputs=(f,)
            else:
                from tiny import transformed
                inputs=(torch.from_numpy(transformed(b.numpy())),b[:,2].long())
            for arm,(m,_,_) in pending.items():
                labels[arm][i:i+len(b)]=m.read(*inputs).argmax(1).numpy()
        for arm,(m,path,back) in pending.items():
            np.testing.assert_array_equal(predict(m,x[:128]),labels[arm][:128])
            store_partial(path,labels[arm],month,lock,back)
        print('shared feature inference',month,seed,kind,len(pending),flush=True)


def infer_seed(month,seed):
    tic=time.perf_counter()
    lock=checked_lock()
    p,done=files(month,seed)
    if done.exists():
        old=replay.read(done)
        assert replay.sha(p)==old["predictions_sha256"] and old['selection_sha256']==replay.sha(HERE/'confirm_lock.json')
        return
    gate=replay.read(HERE/"early_gate/locked.json")
    assert gate["confirm_lock_sha256"]==replay.sha(HERE/"confirm_lock.json")
    print('begin confirmation',month,seed,flush=True)
    d=population(month)
    pred=references(month,seed,d)
    aliases={a:a for a in BASELINES}
    # Save candidates incrementally so a recoverable interruption does not require all previous inference again.
    scratch=OUT/'partials'
    scratch.mkdir(exist_ok=True,parents=True)
    shared_predictions(month,seed,d,lock,scratch)
    for (sha,scale,backhash),labels in signatures(lock,seed).items():
        arm=labels[0]
        chunk=partial_path(scratch,month,seed,sha,scale)
        note=chunk.with_suffix('.json')
        if note.exists():
            rec=replay.read(note)
            assert rec['sha256']==replay.sha(chunk) and rec['lock_sha256']==replay.sha(HERE/'confirm_lock.json')
            v=np.load(chunk)
        else:
            model=load_compact(seed,arm)
            v=predict(model,d['X'])
            store_partial(chunk,v,month,lock,backhash)
        pred[arm]=v
        aliases.update({a:arm for a in labels})
        print(month,seed,labels,'done',round(time.perf_counter()-tic,1),flush=True)
    tmp=p.with_suffix('.tmp')
    with tmp.open('wb') as o: np.savez_compressed(o,id=d['id'],y=d['y'].astype('u1'),day=d['day'],**pred)
    os.replace(tmp,p)
    save_json(done,dict(month=month,seed=seed,n=len(d['y']),selection_sha256=replay.sha(HERE/'confirm_lock.json'),
                        predictions_sha256=replay.sha(p),source_sha256=lock['inputs'][month]['sha256'],
                        aliases=aliases,seconds=time.perf_counter()-tic))


def names_in(lock):
    return list(BASELINES)+list(lock['arms'])


def pred_from(archive,receipt,name):
    return archive[receipt['aliases'][name]].astype('i8')


def div(a,b):
    return np.divide(a,b,out=np.zeros(np.broadcast_shapes(np.shape(a),np.shape(b))),where=b>0)


def f_from_cm(cm):
    return 100*div(2*np.diagonal(cm,axis1=-2,axis2=-1),cm.sum(-1)+cm.sum(-2)).mean(-1)


def summarize():
    lock=checked_lock()
    rows=[];services=[];intervals=[];seed_intervals=[];all_cms={};transfers=[]
    for month in MONTHS:
        d=population(month)
        ys=d['y'].astype('i8')
        boot={}
        unique_days,day_index=np.unique(d['day'],return_inverse=True)
        for seed in SEEDS:
            p,meta=files(month,seed)
            rec=replay.read(meta)
            assert replay.sha(p)==rec['predictions_sha256'] and rec['selection_sha256']==replay.sha(HERE/'confirm_lock.json')
            with np.load(p) as z:
                np.testing.assert_array_equal(z['id'],d['id'])
                np.testing.assert_array_equal(z['y'],ys)
                for exp in d['masks']:
                    mask=d['masks'][exp]
                    y=ys[mask]
                    w=d['weight'][mask]
                    natural_teacher=None
                    teacher_pred=pred_from(z,rec,'teacher')[mask]
                    for arm in names_in(lock):
                        pred=pred_from(z,rec,arm)[mask]
                        result=metrics(y,pred,w)
                        cm=np.asarray(result['cm'])
                        all_cms[f"{month}_s{seed}_{exp}_{arm}"]=cm
                        tp=cm.diagonal()
                        support=cm.sum(1)
                        predicted=cm.sum(0)
                        natural=100*div(2*tp,support+predicted)
                        un=div(cm,support[:,None])
                        uni=100*div(2*un.diagonal(),un.sum(1)+un.sum(0))
                        assert np.sum(support==0)==0
                        if arm=="teacher":
                            natural_teacher=result['natural']
                        npar=COUNTS[arm] if arm in COUNTS else lock['arms'][arm]['seeds'][str(seed)]['nparams']
                        ratio=TEACHER_PARAMS/npar
                        gap=natural_teacher-result['natural']
                        rows.append(dict(month=month,seed=seed,exposure=exp,arm=arm,n=len(y),parameters=npar,
                                         ratio=ratio,natural=result['natural'],uniform=result['uniform'],
                                         accuracy=result['accuracy'],teacher_gap_pp=gap,both_goals=(gap<=2 and ratio>=5)))
                        if exp=="raw":
                            if arm in ("prefix3","prefix2_q1","cnn33","representative","tiny_representative","pre_extra"):
                                for i,lab in enumerate(NAMES):
                                    truth=y==i
                                    a=teacher_pred==i
                                    b=pred==i
                                    tcorrect=w[truth&a].sum()
                                    both=w[truth&a&b].sum()
                                    transfers.append(dict(month=month,seed=seed,arm=arm,service=lab,sample_n=truth.sum(),
                                        weighted_support=w[truth].sum(),teacher_correct_retain_pct=100*both/tcorrect if tcorrect else None,
                                        teacher_correct_student_wrong=w[truth&a&~b].sum(),
                                        teacher_wrong_student_correct=w[truth&~a&b].sum(),
                                        student_additional_fp=w[~truth&~a&b].sum(),
                                        teacher_fp_avoided_by_student=w[~truth&a&~b].sum(),
                                        exact_prediction_agreement_pct=100*w[truth&(teacher_pred==pred)].sum()/w[truth].sum()))
                            for i,lab in enumerate(NAMES):
                                services.append(dict(month=month,seed=seed,arm=arm,service=lab,n=int((y==i).sum()),
                                    represented_support=support[i],true_positive=tp[i],false_positive=predicted[i]-tp[i],
                                    false_negative=support[i]-tp[i],precision=100*div(tp,predicted)[i],
                                    recall=100*div(tp,support)[i],natural_f1=natural[i],uniform_f1=uni[i]))
                            if arm in ("teacher","representative","prefix3","prefix2_q1","cnn33","pre_extra"):
                                # Independent sklearn check, including inverse sampling weights on S.
                                actual=f1_score(y,pred,average="macro",labels=np.arange(20),sample_weight=w,zero_division=0)
                                np.testing.assert_allclose(100*actual,result['natural'],atol=1e-9)
                                by_day=np.bincount((day_index[mask]*20+y)*20+pred,weights=w,
                                                   minlength=len(unique_days)*400).reshape(-1,20,20)
                                boot.setdefault(arm,[]).append(by_day)
        # Same sampled dates for all arms/seeds. Float weighted draws retained in same-site S.
        dr=np.random.default_rng(20261107).multinomial(len(unique_days),np.ones(len(unique_days))/len(unique_days),2000)
        seed_scores={a:f_from_cm(np.einsum('br,srij->bsij',dr,np.stack(v),optimize=True)) for a,v in boot.items()}
        score={a:v.mean(1) for a,v in seed_scores.items()}
        for i,s in enumerate(SEEDS):
            delta=seed_scores['teacher'][:,i]-seed_scores['representative'][:,i]
            lo,hi=np.quantile(delta,[.025,.975])
            upper=np.quantile(delta,.95)
            seed_intervals.append(dict(month=month,seed=s,comparison="teacher-minus-representative",dates=len(unique_days),
                                        q025_pp=lo,q975_pp=hi,one_sided_q95_pp=upper,q95_upper_within_2pp=upper<=2))
        for other in ("teacher","prefix3","prefix2_q1","cnn33","pre_extra"):
            delta=score['representative']-score[other]
            lo,hi=np.quantile(delta,[.025,.975])
            intervals.append(dict(month=month,contrast=f"representative-minus-{other}",cluster="UTC source date",
                                  days=len(unique_days),fitted_seeds=2,draws=len(dr),q025=lo,q975=hi))
    save_csv(OUT/'scores.csv',rows)
    save_csv(OUT/'services.csv',services)
    save_csv(OUT/'paired_days.csv',intervals)
    save_csv(OUT/'per_seed_day_gap.csv',seed_intervals)
    save_csv(OUT/'teacher_transfer.csv',transfers)
    np.savez_compressed(OUT/'confusions.npz',classes=np.asarray(NAMES),**all_cms)
    save_json(OUT/"receipt.json",dict(utc=timestamp(),lock_sha256=replay.sha(HERE/"confirm_lock.json"),
            audit_sha256=replay.sha(HERE/"audit/ready.json"),scores_sha256=replay.sha(OUT/"scores.csv"),
            services_sha256=replay.sha(OUT/"services.csv"),confusions_sha256=replay.sha(OUT/"confusions.npz"),
            transfer_sha256=replay.sha(OUT/"teacher_transfer.csv"),per_seed_interval_sha256=replay.sha(OUT/"per_seed_day_gap.csv"),intervals_sha256=replay.sha(OUT/"paired_days.csv"),
            predictions={f"{m}_s{s}":replay.sha(files(m,s)[0]) for m in MONTHS for s in SEEDS}))


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument('--summarize',action='store_true')
    ap.add_argument('--month',nargs='+',choices=MONTHS,default=list(MONTHS))
    a=ap.parse_args()
    setup()
    OUT.mkdir(exist_ok=True)
    if a.summarize: summarize()
    else:
        for m in a.month:
            for s in SEEDS: infer_seed(m,s)
