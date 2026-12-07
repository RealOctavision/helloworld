"""Dump logits of the already-trained verification CNNs (no new training) on source validation and target months."""
import sys, json, time, numpy as np, torch
from pathlib import Path
H=Path(__file__).resolve().parent; C=H.parent/'2026-11-14_cnn_temporal_confirmation'; R=H.parents[1]; sys.path.insert(0,str(C))
from model import Teacher
from run import transform, infer
p=json.loads((C/'protocol.json').read_text()); dev='mps' if torch.backends.mps.is_available() else 'cpu'; (H/'logits').mkdir(exist_ok=True)
only=sys.argv[1:] 
for month in p['train_months']:
    target=p['target_months'][str(month)]; ev=dict(np.load(C/f'prepared/eval_{target}.npz')); val=dict(np.load(C/f'prepared/val_{month}.npz'))
    for seed in p['seeds']:
        for arm in ['raw','drop_long']:
            name=f'{month}_{seed}_{arm}'; out=H/'logits'/f'{name}.npz'
            if out.exists() or (only and name not in only): continue
            t0=time.time(); m=Teacher(R/p['pretrained_checkpoint'],seed).to(dev); m.load_state_dict(torch.load(C/f'fits/{name}/best.pt',map_location='cpu',weights_only=True)['model'],strict=True)
            le=infer(m,transform(ev['X'],ev['qp'],arm),dev).numpy(); lv=infer(m,transform(val['X'],val['qp'],arm),dev).numpy()
            np.savez_compressed(out,eval=le.astype(np.float16),val=lv.astype(np.float16)); print(name,round(time.time()-t0,1),'s', 'acc',round(float((le.argmax(1)==ev['y']).mean())*100,2),flush=True)
print('DONE')
