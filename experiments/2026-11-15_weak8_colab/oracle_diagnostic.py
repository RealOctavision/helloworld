"""Optimistic per-class bounds on already-examined original reference inputs.

This reads test labels solely for a post-hoc information diagnostic. It is NOT
a trained model, a validation score, or an achievable53-way classification score.
Each class may independently claim groups; their optima may conflict.
"""
from pathlib import Path
import numpy as np,json,hashlib,time
H=Path(__file__).resolve().parent;P=H.parent/'2026-11-15_target90_colab';D=P/'confirmation'
def binary_bounds(group,y,classes=53):
    _,inv,total=np.unique(group,return_inverse=True,return_counts=True);pairs,positive=np.unique(inv.astype('i8')*classes+y,return_counts=True)
    support=np.bincount(y,minlength=classes);bounds=[]
    for c in range(classes):
        keep=pairs%classes==c;pos=positive[keep];size=total[pairs[keep]//classes];order=np.argsort(-(pos/size),kind='stable')
        scores=2*np.cumsum(pos[order])/(np.cumsum(size[order])+support[c]);bounds.append(float(scores.max()) if len(scores) else 0.)
    ambiguous=np.bincount(pairs//classes,minlength=len(total))>1
    return np.array(bounds),float(100*np.sum(total[ambiguous])/len(y)),len(total)
def main():
    b,_,_=binary_bounds(np.array([1,1,1,1]),np.array([0,0,1,1]),2);assert np.allclose(b,2/3)
    b,_,_=binary_bounds(np.arange(4),np.array([0,0,1,1]),2);assert np.array_equal(b,[1.,1.])
    x=np.load(D/'X.npy',mmap_mode='r');s=np.load(D/'flowstats37.npy',mmap_mode='r');y=np.load(D/'y.npy');names=json.loads((H/'assets/classes_manifest.json').read_text())['classes'];result={}
    for scope in ['first30','whole_flow']:
        for arm in ['no_ipt','with_ipt']:
            start=time.monotonic();h=np.empty(len(y),'V16')
            for lo in range(0,len(y),65536):
                xx=x[lo:lo+65536];ss=s[lo:lo+65536];n=len(xx)
                a=np.ascontiguousarray(xx[:,1]*xx[:,2],dtype='<i2') if arm=='no_ipt' else np.ascontiguousarray(xx,dtype='<i4');a=a.view('u1').reshape(n,-1)
                if scope=='whole_flow':a=np.concatenate([a,np.ascontiguousarray(ss[:,:20] if arm=='no_ipt' else ss,dtype='<f4').view('u1').reshape(n,-1)],1)
                h[lo:lo+n]=np.frombuffer(b''.join(hashlib.blake2b(row.tobytes(),digest_size=16).digest() for row in a),dtype='V16')
            bounds,ambiguous,unique=binary_bounds(h,y);track=scope+'_'+arm
            current=np.array(json.loads((P/'final_test/confirmation'/track/'metrics.json').read_text())['overall']['f1']);assert (bounds+1e-9>=current).all()
            result[track]=dict(optimistic_macro_bound=float(bounds.mean()),ambiguity_rows_pct=ambiguous,unique_inputs=unique,services={name:dict(optimistic_binary_f1_bound=float(bounds[c]),current_model_f1=float(current[c])) for c,name in enumerate(names)},seconds=time.monotonic()-start)
            print('ORACLE_DIAGNOSTIC_NOT_MODEL',track,100*bounds.mean(),ambiguous,round(time.monotonic()-start,1),flush=True)
    output=dict(cohort='already inspected original reference4327793',method='For each class independently, sort exact-input groups by positive fraction and maximize binary F1 over prefixes. Average of independent optima is optimistic for mutually-exclusive53-way predictions.',limitations=['Uses true reference labels; cannot be deployed or counted toward90goal.','Optima for different classes may be incompatible.','Hash equality treated as input equality (128bit cryptographic hash).','Continuous timing makes inputs unique without proving generalizable predictive value.','Finite observed-reference bound, not a population bound or external-domain guarantee.'],tracks=result)
    (H/'oracle_diagnostic.json').write_text(json.dumps(output,indent=2)+'\n')
if __name__=='__main__':main()
