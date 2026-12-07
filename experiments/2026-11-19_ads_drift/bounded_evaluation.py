"""Check fixed memory budgets against exact causal history with the same portable weights."""
from history_guard import inputs
from history_tiny import inputs as tiny_inputs
from history_tiny_runtime import adjusted
from bounded_history import replay
from history_rows import D
from shared import *
def apply(q,delta,w,state):
    top=q['top'];raw=q['raw'];geom=q['geom'];p=np.empty(len(top),'u1')
    for lo in range(0,len(p),8192):
        sl=slice(lo,lo+8192);ids=top[sl];z=adjusted(ids,raw[sl],raw[sl]+w*delta[sl],geom[sl].astype('f4'),state)
        p[sl]=ids[np.arange(len(ids)),z.argmax(1)]
    return p
def run(part,low=False):
    key='compact';h,d=inputs(part,key);q=tiny_inputs(part,key);cfg=json.loads((D/'compact_guard_lock.json').read_text());mode=json.loads((D/'compact_head_lock.json').read_text())['winner']['mode']
    with np.load(D/(key+'_head_'+mode+'.npz')) as f:state={k:f[k].astype('f4') for k in f}
    opts=[];suffix='packed' if low else 'bounded';path=D/(suffix+'_lock.json');dev=part=='valid'
    if dev:
        if path.exists():return
        ix=read(P/'cache/valid','ix');x=read(folder('valid'),'X')
        from reserve import keys
        keep=np.flatnonzero(np.concatenate([keys(x[a]).view('<u8').reshape(-1,2)[:,1]%3 for a in np.array_split(ix,10)])==2)
        q={k:v[keep] for k,v in q.items()};d={k:d[k][keep] for k in ['start','host','group','top']};y=read(P/'cache/valid','y')[keep]
        params=[(w,l,c) for w,c in ([(256,'f32'),(512,'f16'),(512,'u8'),(1024,'u8')] if low else [(n,'f32') for n in [128,256,1024,4096]]) for l in [7,21]]
    else:
        frozen=json.loads(path.read_text());params=sorted({(r['width'],r['half_life'],r.get('precision','f32')) for r in frozen['picks'].values()})
    preds={}
    for w,l,precision in params:
        delta,size=replay(h,d,cfg['prior'],w,l,cfg['alpha'],precision)
        weights=[.35,.65,.9,1.3] if dev else sorted({r['weight'] for r in frozen['picks'].values() if (w,l,precision)==(r['width'],r['half_life'],r.get('precision','f32'))})
        for scale in weights:
            p=apply(q,delta,scale,state)
            if dev:
                m=measure(y,p);opts.append(dict(width=w,half_life=l,precision=precision,weight=scale,bytes=size,accuracy=m['accuracy'],f1=m['macro_f1']))
            else:
                for k,r in frozen['picks'].items():
                    if (w,l,scale,precision)==(r['width'],r['half_life'],r['weight'],r.get('precision','f32')):preds[k]=p
        print('fixed memory',part,w,l,size,flush=True)
    if dev:
        result={k:max([r for r in opts if r['bytes']<=b],key=lambda a:(a['accuracy'],a['f1'],-a['bytes'])) for k,b in [('under180k',180000),('under3m',3000000)]}
        with path.open('x') as f:json.dump(dict(picks=result,options=opts,rows=len(y)),f,indent=2)
        return
    y=read(D,part+'_y') if part.startswith('fresh') else read(P/'cache'/part,'y');day=(d['start']//86400).astype('i4')
    before=read(D,part+'_compact_head_pred');res={}
    for k,p in {**preds,'exact':before}.items():
        m=summarize(y,day,p,before);m.update(local_evaluation().number(y,p));res[k]=m
        np.save(D/(part+'_'+suffix+'_'+k+'_pred.npy'),p)
    dump(D/(part+'_'+suffix+'_results.json'),dict(rows=len(y),metrics=res))
if __name__=='__main__':
    setup(2)
    with threadpool_limits(limits=2):run(sys.argv[1],len(sys.argv)>2 and sys.argv[2]=='packed')
