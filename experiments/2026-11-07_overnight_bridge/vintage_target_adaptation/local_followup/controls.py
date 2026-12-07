"""Replay independent frozen raw probabilities, reconcile W47 archived decisions, then apply the fixed W44 output rules."""
import sys
from pathlib import Path
K=Path(__file__).resolve().parent;sys.path.insert(0,str(K.parent))
from vintage_utils import *
from adapter import design
import torch,time
from threadpoolctl import threadpool_limits
from datetime import datetime,timezone

@torch.inference_mode()
def main():
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.backends.nnpack.set_flags(False);threadpool_limits(limits=1)
    sys.path.insert(0,str(D/'teacher'))
    from package_teacher import PackedTeacher
    req=load(K/'target_selection.json');assert sha(K/'target_rows.npz')==req['x_id_rank_row_sha']
    for name,h in req['registered_sources'].items():assert sha(ROOT/name)==h
    with np.load(K/'target_rows.npz') as a:x=a['X'];ids=a['id'];ix=a['row']
    rules=C/'fitted_rules.npz';out={'id':ids};checks={}
    with np.load(rules) as f:
        for role in ['champion','expanded_KD']:
            for sd in [301,302]:
                sname='teacher' if role=='champion' else 'student'
                path=ckpt(role,sd)
                assert sha(path)==req['registered_sources'][str(path.relative_to(ROOT))]
                if role=='champion':model=PackedTeacher(path);fn=model.prob
                else:
                    model=torch.jit.load(str(path),map_location='cpu').eval()
                    def fn(x):
                        p,_=model(torch.from_numpy(x.astype('f4')));return p.numpy()
                q=np.concatenate([fn(x[lo:lo+1024]) for lo in range(0,len(x),1024)])
                assert q.shape==(len(x),20) and np.isfinite(q).all() and q.min()>=0
                np.testing.assert_allclose(q.sum(1),1.,atol=2e-5,rtol=0.)
                t=q.argmax(1)
                primary=W/f'pred_{role}_{sd}.npz';ph=load(primary.with_suffix('.json'))
                assert sha(primary)==ph['sha256']
                with np.load(primary) as p:
                    pos=np.searchsorted(p['rows'],ix)
                    assert np.array_equal(ix,p['rows'][pos]) and np.array_equal(ids,p['id'][pos])
                    np.testing.assert_array_equal(t,p['raw'][pos])
                cp=W/f'confidence_only/W47_{role}_{sd}.npz';meta=load(cp.with_suffix('.json'))
                assert sha(cp)==meta['sha']
                with np.load(cp) as p:
                    lookup={int(v):j for j,v in enumerate(p['id'])};order=np.fromiter((lookup[int(v)] for v in ids),dtype='i8')
                    np.testing.assert_array_equal(t,p['raw'][order])
                    top_err=float(np.max(np.abs(q.max(1)-p['top1'][order])))
                    assert top_err<2e-5
                logits,features=design(q);key=f'{role}_{sd}_1024'
                out[f'raw_{sname}_s{sd}']=t.astype('u1')
                out[f'marginal_{sname}_s{sd}']=(logits+f['marginal_'+key]).argmax(1).astype('u1')
                out[f'residual_{sname}_s{sd}']=(logits+features@f['residual_'+key]).argmax(1).astype('u1')
                checks[key]=dict(n=len(q),primary_archive=sha(primary),prior_maxprob_source=sha(cp),max_prob_err=top_err,
                    primary_argmax_mismatches=0,checkpoint=sha(path))
                print('Legacy control matched',key,len(q),flush=True)
    save(K/'controls.npz',**out)
    dump(K/'controls_lock.json',dict(utc=datetime.now(timezone.utc).isoformat(),target=sha(K/'target_rows.npz'),
        predictions=sha(K/'controls.npz'),source_fit=sha(C/'fit_receipt.json'),weights=sha(rules),checks=checks))
if __name__=='__main__':main()
