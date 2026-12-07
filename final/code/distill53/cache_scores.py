"""Cache student features on development sets. Never use evaluation labels to fit."""
import os
import sys
import numpy as np
import torch
from data import CACHE, DOMAIN, EXP, FlowSet, array
from network import old_model, stats69, auxiliary, input_tensors
import xgboost as xgb

@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    torch.backends.nnpack.set_flags(False)
    small=old_model('accurate')
    compact=old_model('compact')
    tree=xgb.Booster()
    tree.load_model(EXP/'2026-11-21_widehead_final/all53/tree.ubj')
    tree.set_param({'nthread':4})
    for name in ('train','trainplus','spare','fresh11k','valid'):
        data=FlowSet(name)
        rows=np.arange(len(data.y)) if name=='valid' else np.load(CACHE/(name+'_rows.npy'))
        g1=array(DOMAIN/'scores/g815'/name,'z')
        g3=array(DOMAIN/'scores/ens_g3'/name,'z')
        output={}
        for start in range(0,len(rows),1024):
            b=rows[start:start+1024]
            x,s,h,e,t=input_tensors(*data.batch(b))
            f=stats69(s);codes=torch.searchsorted(small.knots,f.T.contiguous(),right=True).T
            margin=tree.inplace_predict(f.numpy(),predict_type='margin')
            swap=.25*(small.forest(codes,f).numpy()-margin)
            # The three frozen domain CNNs use the very same XGBoost margin.
            parts={'g1':g1[b]+swap,'g3':g3[b]+swap,'compact':compact(x,s).numpy(),
                   'accurate':small(x,s).numpy(),'aux':auxiliary(x,f,h,e,t).numpy()}
            for k,v in parts.items():
                if k not in output:
                    output[k]=np.lib.format.open_memmap(CACHE/f'{name}_{k}.npy',mode='w+',dtype='f4',shape=(len(rows),v.shape[1]))
                output[k][start:start+len(b)]=v
        for v in output.values(): v.flush()
        print('cached',name,len(rows),flush=True)
if __name__=='__main__':main()
