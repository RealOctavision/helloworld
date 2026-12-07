"""Label-free test-time correction with handshake-signature groups.
Each target flow belongs to a group g = exact ordered sizes of its server long-header datagrams (plaintext-observable).
Group-conditional class priors pi_g are estimated by EM from the model's own calibrated outputs on unlabeled target flows,
shrunk towards the global estimated prior:  q_i(y) ∝ p_i(y) * pi_g(i)(y) / pi_train(y).
Baselines: raw argmax, global EM prior (classic label-shift correction), hard group majority vote.
Fixed a priori: temperature fitted on the source-month validation set, alpha=10, 30 EM iterations."""
import numpy as np, json
from pathlib import Path
H=Path(__file__).resolve().parent; C=H.parent/'2026-11-14_cnn_temporal_confirmation'
def softmax(z):
    z=z-z.max(1,keepdims=True); e=np.exp(z); return e/e.sum(1,keepdims=True)
def fit_temperature(logits,y):
    best=(1e9,1.0)
    for T in np.exp(np.linspace(np.log(0.3),np.log(5),60)):
        p=softmax(logits/T); nll=-np.log(p[np.arange(len(y)),y]+1e-12).mean()
        if nll<best[0]: best=(nll,T)
    return best[1]
def groups(X,qp):
    d=X[:,1]; s=X[:,2]; srv=((qp.astype(np.int16)&31)>0)&(d<0)
    A=np.where(srv,s,0).astype(np.int64); order=np.argsort(~srv,axis=1,kind='stable'); A=np.ascontiguousarray(np.take_along_axis(A,order,1)[:,:12])
    return np.unique(A.view([('',A.dtype)]*12).ravel(),return_inverse=True)[1].ravel()
def macro_f1(y,pred,K=20):
    cm=np.bincount(y*K+pred,minlength=K*K).reshape(K,K); den=cm.sum(0)+cm.sum(1); f=np.divide(2*np.diag(cm),den,out=np.zeros(K),where=den>0); return float(f.mean()*100),f
def em_global(p,iters=30):
    K=p.shape[1]; pi=np.full(K,1/K)
    for _ in range(iters):
        q=p*pi*K; q/=q.sum(1,keepdims=True); pi=q.mean(0)
    return q,pi
def em_group(p,g,alpha=10.0,iters=30):
    K=p.shape[1]; G=g.max()+1; n=np.bincount(g,minlength=G).astype(float)
    q,pig=em_global(p,iters); pi=np.tile(pig,(G,1))
    for _ in range(iters):
        q=p*pi[g]*K; q/=q.sum(1,keepdims=True)
        S=np.zeros((G,K)); np.add.at(S,g,q); pig=q.mean(0); pi=(S+alpha*pig)/(n[:,None]+alpha)
    return q
def vote(pred,g,K=20):
    G=g.max()+1; cm=np.zeros((G,K),np.int64); np.add.at(cm,(g,pred),1); return cm.argmax(1)[g]
def run_one(logits_eval,logits_val,yval,g,y,alpha=10.0):
    T=fit_temperature(logits_val.astype(np.float64),yval); p=softmax(logits_eval.astype(np.float64)/T); raw=p.argmax(1)
    out={'T':float(T),'raw':macro_f1(y,raw)[0],'global_em':macro_f1(y,em_global(p)[0].argmax(1))[0],'group_vote':macro_f1(y,vote(raw,g))[0],'group_em':macro_f1(y,em_group(p,g,alpha).argmax(1))[0]}
    return out,p
if __name__=='__main__':
    ev=dict(np.load(C/'prepared/eval_202504.npz')); val=dict(np.load(C/'prepared/val_202501.npz')); L=np.load(H/'logits/202501_801_raw.npz'); g=groups(ev['X'],ev['qp'])
    for a in (1.0,10.0,100.0):
        o,_=run_one(L['eval'],L['val'],val['y'],g,ev['y'],a); print('alpha',a,{k:round(v,2) for k,v in o.items()})
