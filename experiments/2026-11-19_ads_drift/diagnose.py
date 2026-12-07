"""Measure feature overlap and morphology in all three reported error directions."""
from shared import *
def hash_rows(a,h=None):
    if h is None:h=np.full(len(a),14695981039346656037,'u8')
    for col in a.T:h=(h^col.astype('u8'))*np.uint64(1099511628211)
    return h
def purity(key,y,p):
    _,inv=np.unique(key,return_inverse=True)
    pair,count=np.unique(inv*53+y,return_counts=True)
    bins=pair//53;label=pair%53;total=np.bincount(inv);best=np.zeros(len(total),'i8')
    np.maximum.at(best,bins,count)
    nclass=np.bincount(bins,minlength=len(total));conflict=nclass[inv]>1
    res={'bins':len(total),'multilabel_rows':int(conflict.sum()),'empirical_minimum_errors':int((total-best).sum()),'pairs':[]}
    for a,b in PAIRS:
        mask=(y==a)&(p==b)
        present=np.zeros(len(total),bool);present[bins[label==b]]=True
        res['pairs'].append(dict(pair=[LABELS[a],LABELS[b]],mixed_with_predicted_label=int(present[inv[mask]].sum()),any_conflict=int(conflict[mask].sum()),shared_any=int((total[inv[mask]]>1).sum())))
    return res
def main():
    d=DATA/'test';x,s,e,y,day=[read(d,k) for k in ['X','s','extra','y','day']];y=y.astype('i8');pred=read(PREV/'full','rerank_accuracy')
    keys=[np.empty(len(y),'u8') for _ in range(5)]
    stat=[]
    for lo in range(0,len(y),8192):
        sl=slice(lo,lo+8192);xx=x[sl];ss=s[sl]
        signed=xx[:,1].astype('i4')*xx[:,2].astype('i4');q=np.sign(signed)*np.ceil(np.abs(signed)/64)
        keys[0][sl]=hash_rows(q[:,:8].astype('i4'))
        keys[1][sl]=hash_rows(q.astype('i4'))
        keys[2][sl]=hash_rows(signed)
        h=hash_rows(xx[:,0].astype('i4'),keys[2][sl].copy());keys[3][sl]=h
        both=np.column_stack([ss,e[sl]]).astype('f4').view('u4')
        keys[4][sl]=hash_rows(both,h)
        stat.append(np.column_stack([(xx[:,1]!=0).sum(1),ss[:,2]+ss[:,3],ss[:,20],ss[:,:2].sum(1),
            (xx[:,2]>=1100).sum(1),ss[:,0]/np.maximum(1,ss[:,:2].sum(1)),(xx[:,1,1:]*xx[:,1,:-1]<0).sum(1)]))
    stat=np.concatenate(stat);fields=['visible_packets','total_packets','duration_s','bytes','large_prefix_packets','outgoing_byte_share','direction_switches']
    rows=[];tri=np.isin(y,GROUP)&np.isin(pred,GROUP)&(y!=pred)
    for a,b in PAIRS:
        miss=(y==a)&(pred==b);right=(y==a)&(pred==a);truth=y==a
        def part(m):return dict(n=int(m.sum()),quantiles={k:np.quantile(stat[m,j],[.1,.5,.9]).tolist() for j,k in enumerate(fields)},
                 full30=float((stat[m,0]==30).mean()),at_most10=float((stat[m,0]<=10).mean()),large100=float((stat[m,1]>=100).mean()))
        slices={}
        for k,m in [('2-9',stat[:,0]<10),('10-19',(stat[:,0]>=10)&(stat[:,0]<20)),('20-29',(stat[:,0]>=20)&(stat[:,0]<30)),('30',stat[:,0]==30)]:
            slices[k]={'support':int((truth&m).sum()),'errors':int((miss&m).sum()),'rate':float((miss&m).sum()/max(1,(truth&m).sum()))}
        rows.append(dict(truth=LABELS[a],pred=LABELS[b],errors=part(miss),correct_same_truth=part(right),length=slices))
    res=dict(rows=len(y),labels=LABELS,three=sum(r['errors']['n'] for r in rows),all_six=int(tri.sum()),confusions=rows,
         overlap={k:purity(keys[j],y,pred) for j,k in enumerate(['first8_width64','first30_width64','exact_signed_30','exact_signed_and_timing','all_canonical_inputs'])})
    assert res['three']==26674
    dump(P/'diagnosis.json',res);print(res['three'],res['all_six'],flush=True)
if __name__=='__main__':main()
