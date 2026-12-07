"""Frozen ITC paired models on H3B YouTube sessions: prediction ratios only.

H3B supplies session/video labels, not per-connection application truth. Thus
these are not recall, accuracy, precision, or a multiclass robustness score.
"""
import csv,hashlib,json,sys
from pathlib import Path
import numpy as np
import torch

HERE=Path(__file__).resolve().parent/'h3b'
OLD=HERE.parents[1]/'2026-11-14_main/external_ipt'
sys.path.insert(0,str(OLD))
from run import ExternalClassifier,configure,predict,digest,dump,state_digest

def csvwrite(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

if __name__=='__main__':
    env=configure('cpu');z=dict(np.load(HERE/'all.npz'));out=HERE/'evaluation';out.mkdir(exist_ok=False)
    runs=json.loads((OLD/'training/results.json').read_text());records=[];checks=[]
    source=[]
    for f in ['train_s701.npz','train_s702.npz','validation.npz']:
        q=np.load(OLD/'bundle'/f);source.extend(q['X'])
    h=lambda x:hashlib.sha256(np.ascontiguousarray(x[1:]).tobytes()).hexdigest()
    overlap=set(map(h,source))&set(map(h,z['X']));assert not overlap
    for r in runs:
        arm,seed=r['arm'],r['seed'];checkpoint=OLD/'training'/f'{arm}_s{seed}'/'best.pt'
        assert digest(checkpoint)==r['best_sha256']
        model=ExternalClassifier(OLD/'bundle/public_checkpoint.pth',seed,arm)
        model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True)['model'])
        before=state_digest(model);x=torch.tensor(z['X']);logits=predict(model,x).numpy();pred=logits.argmax(1)
        if arm=='no_ipt':
            changed=x.clone();changed[:,0]=65000
            assert torch.equal(predict(model,x),predict(model,changed))
        assert state_digest(model)==before
        np.savez_compressed(out/f'{arm}_s{seed}.npz',id=z['id'],logits=logits,scenario=z['scenario'],capture=z['capture'])
        checks.append(dict(arm=arm,seed=seed,checkpoint_sha256=r['best_sha256'],frozen=True))
        for group in sorted(set(z['scenario']))+['pooled']:
            mask=z['scenario']==group if group!='pooled' else np.ones(len(pred),bool)
            caps=sorted(set(z['capture'][mask]));ratios=[float(np.mean(pred[mask&(z['capture']==c)]==2)) for c in caps]
            records.append(dict(group=group,seed=seed,arm=arm,connections=int(mask.sum()),captures=len(caps),
                youtube_prediction_ratio=float(np.mean(pred[mask]==2)),capture_mean_youtube_prediction_ratio=float(np.mean(ratios)),
                google_play_prediction_ratio=float(np.mean(pred[mask]==0)),instagram_prediction_ratio=float(np.mean(pred[mask]==1))))
    summary=[]
    for group in sorted(set(z['scenario']))+['pooled']:
        rr=[r for r in records if r['group']==group];row={k:rr[0][k] for k in ['group','connections','captures']}
        for arm in ['no_ipt','with_ipt']:
            for key in ['youtube_prediction_ratio','capture_mean_youtube_prediction_ratio']:
                row[arm+'_'+key]=float(np.mean([r[key] for r in rr if r['arm']==arm]))
        row['prediction_ratio_delta_pp']=100*(row['with_ipt_youtube_prediction_ratio']-row['no_ipt_youtube_prediction_ratio'])
        summary.append(row)
    csvwrite(out/'overall.csv',summary);csvwrite(out/'per_seed.csv',records)
    dump(out/'verification.json',dict(environment=env,checks=checks,source_size_dir_overlap=len(overlap),no_ipt_invariant=True))
    dump(out/'summary.json',dict(metric='YouTube prediction share among qualifying QUIC connections from YouTube sessions; no per-connection ground truth',
        scope='First 32 MiB of 9 selected captures; geographically named groups are descriptive, no isolated location causal effect',overall=summary))
    print(json.dumps(summary,indent=2))
