"""Paired hard/random replacement; exact class/month matching and TRAIN only."""
import argparse
from core import *

def main():
    p=argparse.ArgumentParser();p.add_argument('--device',default='cpu');a=p.parse_args();setup(2)
    out=HERE/'hard_negative';out.mkdir(exist_ok=True);assert not (out/'manifest.json').exists()
    t=time.monotonic();d=load_arrays();base=np.load(DATA/'train_cap2000.npy');pool=np.load(DATA/'train_cap30000.npy')
    candidates=np.setdiff1d(pool,base);assert (d['split'][candidates]==0).all()
    y=np.array(d['y'][candidates]);month=np.array(d['month'][candidates]);margins=[];models=[]
    for arm in ['no_ipt','with_ipt']:
        path=HERE/'runs'/f'base_{arm}_s815';assert (path/'complete.json').exists()
        ck=torch.load(path/'best.pt',map_location='cpu',weights_only=True)
        m=Classifier(815,arm).to(a.device);m.load_state_dict(ck['state']);m.eval()
        bias=np.array(ck['correction']['bias'],dtype='f4');margin=np.zeros(len(candidates),'f4')
        for start in range(0,len(candidates),4096):
            ix=candidates[start:start+4096];z=infer(m,d['X'],ix,a.device,batch=512)+bias
            yy=y[start:start+len(ix)];true=z[np.arange(len(ix)),yy].copy();z[np.arange(len(ix)),yy]=-np.inf
            margin[start:start+len(ix)]=z.max(1)-true
        margins.append(margin);models.append(dict(arm=arm,checkpoint_sha256=sha(path/'best.pt')))
        print('MINED',arm,len(candidates),'sec',round(time.monotonic()-t,1),flush=True)
    score=np.mean(margins,axis=0);rng=np.random.default_rng(2026111502)
    hard=[];control=[];records=[]
    for c in range(C):
        original=base[d['y'][base]==c];cc=np.flatnonzero(y==c)
        replace=min(len(original)//2,len(cc));retain=rng.choice(original,len(original)-replace,replace=False)
        if replace:
            # Rank boundary mistakes; cap the most extreme 5% to reduce outlier concentration.
            cutoff=np.quantile(score[cc],.95);eligible=cc[score[cc]<=cutoff]
            if len(eligible)<replace:eligible=cc
            selected=eligible[np.argsort(score[eligible],kind='stable')[-replace:]]
            random=[]
            for month_id in np.unique(month[selected]):
                n=int((month[selected]==month_id).sum());options=cc[month[cc]==month_id]
                random.extend(rng.choice(options,n,replace=False))
            random=np.array(random,dtype='i8')
            hard.append(np.concatenate([retain,candidates[selected]]));control.append(np.concatenate([retain,candidates[random]]))
            records.append(dict(class_index=c,replaced=replace,retained=len(retain),hard_mean_margin=float(score[selected].mean()),random_mean_margin=float(score[random].mean())))
        else:
            hard.append(retain);control.append(retain);records.append(dict(class_index=c,replaced=0,retained=len(retain)))
    hi=np.sort(np.concatenate(hard));ri=np.sort(np.concatenate(control))
    assert len(hi)==len(base)==len(ri) and len(np.unique(hi))==len(hi) and len(np.unique(ri))==len(ri)
    for m in np.unique(d['month']):
        assert np.array_equal(np.bincount(d['y'][hi][d['month'][hi]==m],minlength=C),np.bincount(d['y'][ri][d['month'][ri]==m],minlength=C))
    assert np.array_equal(np.bincount(d['y'][hi],minlength=C),np.bincount(d['y'][base],minlength=C))
    np.save(out/'hard_indices.npy',hi);np.save(out/'random_indices.npy',ri);np.save(out/'candidate_margins.npy',score)
    np.save(out/'candidate_indices.npy',candidates)
    dump(out/'manifest.json',dict(models=models,training_rows=len(hi),candidate_labels_examined=len(candidates),
        total_unique_training_labels_available=len(pool),same_training_class_month_counts=True,shared_retained_rows=True,
        method='Replace up to half per class by average calibrated competitor-minus-true margin of the two baseline arms, excluding top5% extreme margins. Random replacement control has identical class/month counts.',
        test_accessed=False,calibration_selection_not_mined=True,classes=records,elapsed_seconds=time.monotonic()-t))
    print('HARD_READY',len(hi),round(time.monotonic()-t,1),flush=True)

if __name__=='__main__':main()
