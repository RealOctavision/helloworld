"""Paired uncertainty after frozen test scoring; never used for training."""
import argparse
from core import *

def score_cm(cm):
    tp=np.diagonal(cm,axis1=-2,axis2=-1)
    den=cm.sum(-1)+cm.sum(-2)
    f=np.divide(2*tp,den,out=np.zeros_like(tp,dtype='f8'),where=den>0)
    return f.mean(-1),f

def main():
    p=argparse.ArgumentParser();p.add_argument('--freeze',required=True);p.add_argument('--runs',nargs='+',required=True)
    p.add_argument('--reference',required=True);p.add_argument('--group-replicates',type=int,default=300)
    p.add_argument('--day-replicates',type=int,default=1000);a=p.parse_args();setup(2)
    names=a.runs;assert a.reference in names;fr=json.loads(Path(a.freeze).read_text())
    frozen={r['run']:r for r in fr['candidates']};assert set(names)<=set(frozen)
    ix=np.load(DATA/'test_indices.npy');y=np.array(np.load(DATA/'y.npy',mmap_mode='r')[ix],dtype='i8')
    codes=[];point=[]
    for name in names:
        folder=HERE/'full_test'/name;ev=json.loads((folder/'evaluation.json').read_text())
        assert ev['checkpoint_sha256']==frozen[name]['checkpoint_sha256'] and ev['bias_sha256']==frozen[name]['bias_sha256']
        pred=np.load(folder/'predictions.npy').astype('i8');assert len(pred)==len(y)
        codes.append(y*C+pred);point.append(metric(y,pred)['macro_f1'])
    groups=np.ascontiguousarray(np.load(DATA/'group_hash.npy',mmap_mode='r')[ix]).view('V16').reshape(-1)
    _,gi=np.unique(groups,return_inverse=True);ng=int(gi.max()+1)
    days=np.array(np.load(DATA/'day.npy',mmap_mode='r')[ix]);ud,di=np.unique(days,return_inverse=True)
    rng=np.random.default_rng(1015815);gscore=np.empty((a.group_replicates,len(names)))
    for b in range(a.group_replicates):
        weights=rng.poisson(1,ng)[gi]
        for j,code in enumerate(codes):
            cm=np.bincount(code,weights=weights,minlength=C*C).reshape(C,C);gscore[b,j]=score_cm(cm)[0]
    weights=rng.multinomial(len(ud),np.full(len(ud),1/len(ud)),a.day_replicates)
    dscore=[]
    for code in codes:
        cms=np.bincount(di*C*C+code,minlength=len(ud)*C*C).reshape(len(ud),C*C)
        res=(weights.astype('f8')@cms.astype('f8')).reshape(a.day_replicates,C,C);dscore.append(score_cm(res)[0])
    dscore=np.stack(dscore,axis=1);ref=names.index(a.reference);rows=[]
    ci=lambda x:(100*np.quantile(x,[.025,.975])).tolist()
    for j,name in enumerate(names):rows.append(dict(run=name,macro_f1_pct=100*point[j],
        input_group_ci95_pct=ci(gscore[:,j]),day_ci95_pct=ci(dscore[:,j]),
        difference_vs_reference_pp=100*(point[j]-point[ref]),
        paired_input_group_difference_ci95_pp=ci(gscore[:,j]-gscore[:,ref]),
        paired_day_difference_ci95_pp=ci(dscore[:,j]-dscore[:,ref])))
    out=HERE/'final_uncertainty.json';assert not out.exists()
    dump(out,dict(reference=a.reference,rows=rows,test_rows=len(ix),unique_input_groups=ng,days=len(ud),
        group_replicates=a.group_replicates,day_replicates=a.day_replicates,seed=1015815,
        freeze_sha256=sha(a.freeze),method='Paired Poisson cluster bootstrap on SIZE/DIR input groups; separate paired multinomial day bootstrap. Fixed53 Macro-F1. Describes within-corpus sampling uncertainty, not unseen-site shift.'))
    print(json.dumps(rows,ensure_ascii=False),flush=True)

if __name__=='__main__':main()
