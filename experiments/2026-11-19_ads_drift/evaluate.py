"""Full-denominator paired evaluation and reproducible row-aligned predictions."""
from shared import *
import csv
import hashlib
import importlib

def prediction(part,name):
    path=P/'cache'/part
    if name=='base':return read(path,'score').argmax(1)
    if name.startswith('boost_'):return importlib.import_module('boost').apply(part,name[6:])
    if name.startswith('evidence_'):return importlib.import_module('evidence_rank').apply(part,name[9:])
    if name.startswith('duel_'):return importlib.import_module('duels').apply(part,name[5:])
    if name.startswith('mixture_'):return importlib.import_module('mixture').apply(part,name[8:])
    if name.startswith(('all_','tri_')):return sequence_apply(part,name)
    if name.startswith('fold_'):return importlib.import_module('graph_scan').prediction(part,name[5:])
    if name.startswith('slim_'):return importlib.import_module('slim').score(part,name[5:])
    if name.startswith('sub_'):return importlib.import_module('subtypes').apply(part,name[4:])
    if name.startswith('family_'):return importlib.import_module('measurement').apply(part,name[7:])
    if name.startswith('net_'):return importlib.import_module('conditional_net').apply(part,name[4:])
    if name.startswith('retrieve_'):return importlib.import_module('retrieval').apply(part,name[9:])
    if name.startswith('near_'):return importlib.import_module('neighbours').apply(part,name[5:])
    if name.startswith('odds_'):return importlib.import_module('service_odds').apply(part,name[5:])
    if name.startswith('repair_'):return importlib.import_module('repair').apply(part,name[7:])
    if name.startswith('cycle_'):return importlib.import_module('cycle_calibration').apply(part,name[6:])
    if name.startswith('mask_'):return importlib.import_module('graph_ablation').apply(part,name[5:])
    if name.startswith('blend_'):return importlib.import_module('blend').apply(part,name[6:])
    if name.startswith('complement_'):return importlib.import_module('complement').apply(part,name[11:])
    if name.startswith('hidden_'):return importlib.import_module('hidden_rivals').apply(part,name[7:])
    if name.startswith('motif_'):return importlib.import_module('motif').apply(part,name[6:])
    if name.startswith('fusion_'):return importlib.import_module('multi_view').apply(part,name[7:])
    if name.startswith('chooser_'):return importlib.import_module('chooser').apply(part,name[8:])
    if name.startswith('domain_'):return importlib.import_module('domain_pair').apply(part,name[7:])
    if name.startswith('calfamily_'):return importlib.import_module('local_family').apply(part,name[10:])
    raise ValueError(name)

def sequence_apply(part,name):
    import sequence as seq
    ck=torch.load(P/'runs'/(name+'.pt'),map_location='cpu',weights_only=True)
    group=ck['group'].numpy();base=read(P/'cache'/part,'score');p=base.argmax(1)
    rows=np.arange(len(p)) if len(group)==53 else np.flatnonzero(np.isin(p,group))
    net=seq.PacketNet(len(ck['mean']),len(group),ck['subcount']);net.load_state_dict(ck['state'])
    for start in range(0,len(rows),8192):
        ix=rows[start:start+8192]
        data=seq.build(part,ix,ck['header']);b=base[ix][:,group];b-=b.max(1,keepdims=True)
        data['b']=b;v=seq.output(net,seq.ready(data,ck['mean'].numpy(),ck['std'].numpy()))
        p[ix]=group[(b+ck['choice']['mix']*v).argmax(1)]
    return p

def number(y,p):
    cm=np.bincount(y.astype('i8')*53+p,minlength=2809).reshape(53,53)
    counts=[int(cm[i,j]) for i,j in PAIRS]
    return dict(three=sum(counts),direction=counts,six=int(cm[np.ix_(GROUP,GROUP)].sum()-cm.diagonal()[GROUP].sum()),
                correct=int(np.trace(cm)),other50_correct=int(cm.diagonal().sum()-cm.diagonal()[GROUP].sum()))

def table(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)

def inspect(part,name,p):
    dst=P/'scores'/part;dst.mkdir(exist_ok=True,parents=True);cache=P/'cache'/part
    y=read(cache,'y');day=read(folder(part),'day') if part=='test' else read(cache,'day')
    if len(y)!=len(day):raise ValueError(part)
    base=read(cache,'score').argmax(1)
    res=summarize(y,day,p,base)
    res.update(number(y,p),rows=len(y),calendar_days=len(np.unique(day)),baseline=number(y,base),
               needed_for_95=max(0,int(np.ceil(.95*len(y)))-int((p==y).sum())))
    month=day.astype('datetime64[D]').astype('datetime64[M]');months=[]
    for mo in np.unique(month):
        ix=month==mo;yv=y[ix];vv=p[ix];bb=base[ix];a=measure(yv,vv);b=measure(yv,bb)
        months.append(dict(month=str(mo),rows=len(yv),accuracy=a['accuracy'],macro_f1=a['macro_f1'],
            delta_accuracy_pp=100*(a['accuracy']-b['accuracy']),delta_macro_f1_pp=100*(a['macro_f1']-b['macro_f1']),
            delta_three=number(yv,vv)['three']-number(yv,bb)['three']))
    old=measure(y,base);per=[]
    for c in range(53):
        m=y==c;per.append(dict(service=LABELS[c],flows=int(m.sum()),f1=res['per_class_f1'][c],
            delta_f1_pp=100*(res['per_class_f1'][c]-old['class_f1'][c]),
            fixed=int(((base!=c)&(p==c)&m).sum()),broken=int(((base==c)&(p!=c)&m).sum())))
    table(dst/(name+'_months.csv'),months);table(dst/(name+'_services.csv'),per)
    dump(dst/(name+'.json'),res)
    print(part,name,round(res['accuracy']*100,4),round(res['macro_f1']*100,4),res['three'],res['corrected']-res['broken'],flush=True)

def run(part,names):
    for name in names:
        p=prediction(part,name).astype('u1')
        assert p.shape==read(P/'cache'/part,'y').shape and (p<53).all()
        np.save(P/'cache'/part/(name+'_pred.npy'),p)
        inspect(part,name,p)

if __name__=='__main__':
    setup(2)
    with threadpool_limits(limits=2):run(sys.argv[1],sys.argv[2:])
