"""Past-only inputs for testing the directional-pair design under a real time shift."""
from strong500_runtime import observed,fixed_raw,ft,month,original_support,signature
from shared import P,read,dump,setup,np,threadpool_limits
from classifier import flow_features
import sys
DIR=P/'forward_pairs';DIR.mkdir(exist_ok=True)
MONTHS=('202412','202501','202502','202503','202504','202505')
def build():
    history=original_support();seen=[];base=ft.network('results');tree,bias=fixed_raw('results')
    for mo in MONTHS:
        dst=DIR/mo;dst.mkdir(exist_ok=True)
        if (dst/'ready.json').exists():
            seen.append(read(dst,'signature'));continue
        fitting=mo<'202502';valid=mo=='202502';d=month(mo,'train' if fitting else 'valid' if valid else 'test',True)
        x=d['x'];g=signature(x);foreign=np.unique(np.concatenate(([history] if not fitting else [])+seen)) if (not fitting or seen) else None
        if foreign is not None:
            k=np.searchsorted(foreign,g).clip(0,len(foreign)-1);rows=np.flatnonzero(foreign[k]!=g)
        else:rows=np.arange(len(x))
        # Keep natural group multiplicities within each month; separate months cannot share a shape.
        rng=np.random.default_rng(68119+int(mo))
        if fitting and len(rows)>183000:rows=np.sort(rng.choice(rows,183000,False))
        x,s,e,y,day=[d[n][rows] for n in ('x','s','e','y','day')]
        keep_sig=np.unique(g[rows]);seen.append(keep_sig);np.save(dst/'signature.npy',keep_sig)
        for k,v in [('y',y),('day',day)]:np.save(dst/(k+'.npy'),v)
        raw=[];fs=[]
        for lo in range(0,len(rows),8192):
            sl=slice(lo,lo+8192);z=observed(base,tree,bias,x[sl],s[sl])['z'];raw.append(z)
            fs.append(flow_features(x[sl],s[sl],e[sl],'aligned').astype('f2'))
        np.save(dst/'score.npy',np.concatenate(raw));np.save(dst/'features.npy',np.concatenate(fs))
        dump(dst/'ready.json',dict(rows=len(y),month=mo,classes=len(np.unique(y)),days=len(np.unique(day)),source='natural M calendar/shape fold',filters='all previous month shapes and, at evaluation, original historical frozen-teacher training, calibration, selection, prior ORIG benchmark patterns'))
        print('past-only graph input',mo,len(y),flush=True)
if __name__=='__main__':
    setup(2)
    with threadpool_limits(limits=2):build()
