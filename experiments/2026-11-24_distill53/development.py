"""Matched development comparison of tree replacement and distilled heads before export."""
import numpy as np
import torch
from data import CACHE,HERE,DOMAIN,FlowSet,array,dump
from network import Residual
from fit import macro,pattern

@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    ds=FlowSet('valid')
    rows=np.arange(len(ds.y));sel=np.concatenate([pattern(ds.x[ds.original(b)])%2!=0 for b in np.array_split(rows,48)])
    masks={'all':np.ones(len(rows),bool),'selection':sel}
    scores={}
    for k,src in [('g1','g815'),('g3','ens_g3')]:
        z=array(DOMAIN/'scores'/src/'valid','z')
        scores[k+'_original_tree']={s:macro(ds.y[m],z[m].argmax(1)) for s,m in masks.items()}
    aux=torch.from_numpy(np.load(CACHE/'valid_aux.npy'))
    for k in ('compact','accurate','g1','g3'):
        z=torch.from_numpy(np.load(CACHE/f'valid_{k}.npy'))
        ck=torch.load(CACHE/f'{k}_head.pt',weights_only=True);head=Residual(ck['width']).eval()
        head.load_state_dict(ck['head'])
        out=torch.cat([(x+ck['mix']*head(x,a)+ck['bias']).argmax(1) for x,a in zip(z.split(2048),aux.split(2048))]).numpy()
        raw=z.argmax(1).numpy()
        scores[k+'_base']={s:macro(ds.y[m],raw[m]) for s,m in masks.items()}
        scores[k+'_distilled']={s:macro(ds.y[m],out[m]) for s,m in masks.items()}
    dump(HERE/'development.json',dict(scores=scores,rows={k:int(v.sum()) for k,v in masks.items()}))
    print(scores,flush=True)
if __name__=='__main__':main()
