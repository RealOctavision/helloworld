"""Portable NumPy head over a student's four scores, causal correction, and packet statistics."""
import numpy as np
def packet_inputs(x,s):
    d=x[:,1];size=x[:,2];n=(d!=0).sum(1);up=(d>0).sum(1)
    features=[n/30,up/np.maximum(n,1),((d[:,1:]!=d[:,:-1])&(d[:,1:]!=0)).sum(1)/20]
    for sign in (1,-1):
        mask=d==sign;cnt=mask.sum(1);ordered=np.sort(np.where(mask,size,0),axis=1)
        for k in (1,2,4,8):features.append(ordered[:,-k]/1500)
        for i in (0,1,2,3):
            ix=np.argmax(mask&(np.cumsum(mask,axis=1)==i+1),axis=1)
            features.append(np.where(cnt>i,size[np.arange(len(x)),ix],0)/1500)
    features.extend([np.log1p(np.maximum(s[:,k],0)).clip(0,21)/15 for k in (0,1,2,3,20)])
    return np.column_stack(features).astype('f4')
def observe(raw,corrected,geom):
    raw=raw-raw.max(1,keepdims=True);corrected=corrected-corrected.max(1,keepdims=True)
    return np.column_stack([raw.clip(-12,0)/5,corrected.clip(-12,0)/5,(corrected-raw).clip(-6,6)/4,geom]).astype('f4')
def adjusted(top,raw,corrected,geom,state):
    common=observe(raw,corrected,geom);shared=common@state['common_weight'].T+state['common_bias']
    role=state['embedding'][top];winner=role[:,0]@state['winner_weight'].T
    four=np.eye(4,dtype='f4')[None,:,:]@state['rank_weight'].T
    hidden=np.tanh(shared[:,None,:]+winner[:,None,:]+role@state['role_weight'].T+four)
    delta=np.tanh(hidden@state['out_weight'].T+state['out_bias'])[:,:,0]*3.
    return corrected+float(state['mix'].item())*delta
