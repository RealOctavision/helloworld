"""Two fixed, label-blind weeks of 2022 traffic. Preserve the published 45th-week rows."""
from shared import *
from chron_data import S
from metadata import EXTRA
import datetime
import tables

def build(week):
    out=P/'cache'/f'week{week}';out.mkdir(exist_ok=True)
    if (out/'ready.json').exists():return
    raw=P.parent/'2026-11-18_quic_tls_comparison/public_data/CESNET-QUIC22-XS.h5'
    rng=np.random.default_rng(220000+week);model=ApplicationClassifier()
    records={k:[] for k in ['X','s','extra','y','day','z','v','score']};screened=0
    with tables.open_file(raw) as h:
        for node in sorted(h.root.flows._f_iter_nodes(),key=lambda n:n.name):
            day=datetime.datetime.strptime(node.name[1:],'%Y%m%d').date()
            if day.isocalendar()[:2]!=(2022,week):continue
            tags=dict(node.get_enum('APP'));lookup=np.full(max(tags.values())+1,-1)
            for j,name in enumerate(LABELS):lookup[tags[name]]=j
            for lo in range(0,node.nrows,32768):
                r=node.read(lo,min(node.nrows,lo+32768));sel=rng.random(len(r))<.05;screened+=sel.sum()
                r=r[sel];keep=lookup[r['APP']]>=0;r=r[keep];y=lookup[r['APP']].astype('u1')
                if not len(y):continue
                xx=r['PPI'].astype('i4');xx[:,0]=xx[:,0].clip(0,65000);xx[:,2]=xx[:,2].clip(1,1500);xx*=xx[:,1:2]!=0
                s=np.column_stack([r[k] for k in S]).astype('f4');e=np.column_stack([r[k] for k in EXTRA]).astype('f4')
                for k,v in [('X',xx),('s',s),('extra',e),('y',y),('day',np.full(len(y),(day-datetime.date(1970,1,1)).days,'i4'))]:
                    records[k].append(v)
                for j in range(0,len(y),512):
                    sl=slice(j,j+512);x=xx[sl].astype('f4')
                    z,v,n=model.components(x,s[sl],e[sl])
                    _,score=target_scores(z,v,n,shape_features(x,s[sl],e[sl]),model)
                    for k,a in [('z',z),('v',v),('score',score)]:records[k].append(a.astype('f4'))
    for k,pieces in records.items():np.save(out/(k+'.npy'),np.concatenate(pieces))
    y=read(out,'y');assert len(np.unique(y))==53
    if week==45:
        with np.load(PREV/'week45_predictions.npz') as ref:
            assert np.array_equal(y,ref['y'])
            assert np.array_equal(read(out,'score').argmax(1),ref['rerank'])
    np.save(out/'ix.npy',np.arange(len(y)))
    dump(out/'ready.json',dict(rows=len(y),screened=int(screened),days=len(np.unique(read(out,'day')))))
    print(week,len(y),flush=True)

if __name__=='__main__':
    setup(2)
    with threadpool_limits(limits=2):
        for week in sys.argv[1:]:build(int(week))
