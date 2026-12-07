"""Recover frozen four-candidate scores, checking every available decision against its receipt."""
from shared import *
from history_rows import D
from multi_view import load,data,attach,output
def run(part):
    name=json.loads((P/'final_lock.json').read_text())['header_only']
    root=P/'cache'/part;b=read(root,'score')
    top=np.empty((len(b),4),'u1');scores=np.empty((len(b),4),'f4')
    for lo in range(0,len(b),16384):
        sl=slice(lo,lo+16384);q=b[sl];ids=np.argsort(-q,axis=1,kind='stable')[:,:4]
        top[sl]=ids;vv=np.take_along_axis(q,ids,1);scores[sl]=vv-vv[:,:1]
    cfg,net=load(P/'runs'/name);rr,mats=data(part,cfg['members'],cfg['parent'])
    with torch.inference_mode():
        for lo in range(0,len(rr),4096):
            sl=slice(lo,lo+4096);r=rr[sl];v=attach([a[sl] for a in mats],part,r,cfg['mode'])
            zz=output(net,v,cfg['mode']);prior=v[2].numpy();scores[r]=prior+cfg['choice']['mix']*(zz-prior)
    pred=top[np.arange(len(b)),scores.argmax(1)]
    fn=root/(name+'_pred.npy')
    if fn.is_file():assert np.array_equal(pred,np.load(fn,mmap_mode='r'))
    if part=='valid':
        assert abs((pred==read(root,'y')).mean()-cfg['choice']['acc'])<1.e-8
    np.savez(D/(part+'_outputs.npz'),top=top,scores=scores,pred=pred)
    print('validated four-candidate output',part,len(b),flush=True)
if __name__=='__main__':
    setup(2)
    with threadpool_limits(limits=2):run(sys.argv[1])
