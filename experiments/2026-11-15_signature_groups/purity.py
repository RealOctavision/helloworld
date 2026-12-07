"""Premise check: do flows sharing the same handshake size signature share a service?
Signature uses only plaintext-observable values: sizes of server-direction datagrams flagged long-header (QUIC_PACKETS & 31)."""
import numpy as np, json, collections
from pathlib import Path
H=Path(__file__).resolve().parent; C=H.parent/'2026-11-14_cnn_temporal_confirmation/prepared'
def sigs(X,qp):
    d=X[:,1]; s=X[:,2]; lh=((qp.astype(np.int16)&31)>0)&(d!=0); srv=lh&(d<0)
    A=np.where(srv,s,0).astype(np.int64)                      # ordered server long-header sizes (zeros elsewhere)
    # compact so position among server LH datagrams matters, not absolute position
    order=np.argsort(~srv,axis=1,kind='stable'); A=np.take_along_axis(A,order,1)[:,:12]
    keyA=np.ascontiguousarray(A).view([('',A.dtype)]*A.shape[1]).ravel()
    tot=A.sum(1); first_c=s[:,0]
    return {'server_LH_sizes':np.unique(keyA,return_inverse=True)[1],'server_LH_total':np.unique(tot,return_inverse=True)[1],
            'sizes+first_client':np.unique(np.stack([np.unique(keyA,return_inverse=True)[1],first_c],1),axis=0,return_inverse=True)[1]}
def report(name,X,qp,y):
    out={}
    Hy=-sum(p*np.log2(p) for p in np.bincount(y)/len(y) if p>0)
    for k,g in sigs(X,qp).items():
        g=g.ravel(); n=g.max()+1; cm=np.zeros((n,20),np.int64); np.add.at(cm,(g,y),1); size=cm.sum(1); maj=cm.argmax(1); pred=maj[g]
        f=[2*((y==c)&(pred==c)).sum()/max(((y==c).sum()+(pred==c).sum()),1) for c in range(20)]
        p=cm/np.maximum(size[:,None],1); Hc=-(np.where(p>0,p*np.log2(np.where(p>0,p,1)),0)).sum(1); Hcond=(Hc*size).sum()/size.sum()
        out[k]=dict(groups=int(n),flows_in_groups_ge20=float(size[size>=20].sum()/size.sum()),majority_accuracy=float((pred==y).mean()),majority_macro_f1=float(np.mean(f)),
                    label_info_explained=float(1-Hcond/Hy),flows_in_groups_purity_ge90=float(size[(cm.max(1)/np.maximum(size,1))>=0.9].sum()/size.sum()))
    print(name,json.dumps(out,indent=0)); return out
res={}
for nm in ['eval_202504','eval_202410']:
    z=np.load(C/f'{nm}.npz'); res[nm]=report(nm,z['X'],z['qp'],z['y'])
(H/'purity.json').write_text(json.dumps(res,indent=1))
