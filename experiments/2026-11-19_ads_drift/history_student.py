"""Score each stand-alone student and its own label-free history, independent of the teacher."""
from shared import *
from history_rows import D
from slim import AppClassifier,package_for
from sequence import source
def raw(key,parts):
    cfg=json.loads((P/'final_lock.json').read_text());name=cfg[key];model=AppClassifier(package_for(name[5:]))
    for part in parts:
        dst=D/(part+'_'+key+'_outputs.npz')
        if dst.is_file():continue
        if part.startswith('fresh'):x=read(D,part+'_X');s=read(D,part+'_s');ix=np.arange(len(x))
        else:ix,x,s,_=source(part)
        ids=[];scores=[]
        with torch.inference_mode():
            for j in range(0,len(ix),512):
                r=ix[j:j+512];a=torch.from_numpy(x[r].astype('f4'));b=torch.from_numpy(s[r].astype('f4'));z=model.net(a,b).numpy()
                top=np.argsort(-z,axis=1,kind='stable')[:,:4];v=np.take_along_axis(z,top,1);v-=v[:,:1].copy()
                ids.append(top.astype('u1'));scores.append(v)
                if j%524288==0:print('portable raw history inputs',key,part,j,len(ix),flush=True)
        t=np.concatenate(ids);q=np.concatenate(scores);pred=t[:,0]
        ref=P/'cache'/part/(name+'_pred.npy')
        if ref.is_file():assert np.array_equal(pred,np.load(ref,mmap_mode='r')),(part,key)
        np.savez(dst,top=t,scores=q,pred=pred);print('verified',key,part,len(ix),flush=True)
if __name__=='__main__':
    setup(2)
    with threadpool_limits(limits=2):raw(sys.argv[1],sys.argv[2:])
