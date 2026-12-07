"""Forward-only raw 20-class probabilities in each label-blind target panel's locked row order."""
from vintage_utils import *
import torch,time
from threadpoolctl import threadpool_limits

@torch.inference_mode()
def main(split):
    check();torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.backends.nnpack.set_flags(False);threadpool_limits(limits=1)
    sys.path.insert(0,str(D/'teacher'))
    from package_teacher import PackedTeacher
    p=C/(split+'_rows.npz');sr=load(C/(split+'_selection.json'));assert sha(p)==sr['x_id_rank_row_sha']
    with np.load(p) as a:x=a['X'];ids=a['id'];ranks=a['rank']
    assert np.array_equal(mix64(ids,DAT[split][-1]),ranks)
    original=load(C/'lock.json')['files'];summary={}
    for role in ['champion','expanded_KD']:
        for sd in [301,302]:
            started=time.monotonic();path=ckpt(role,sd);assert sha(path)==original[str(path.relative_to(ROOT))]
            if role=='champion':
                model=PackedTeacher(path);fn=model.prob
            else:
                model=torch.jit.load(str(path),map_location='cpu').eval()
                def fn(x):
                    p,_=model(torch.from_numpy(x.astype('f4')))
                    return p.numpy()
            q=np.concatenate([fn(x[lo:lo+1024]) for lo in range(0,len(x),1024)])
            assert q.shape==(len(x),20) and np.isfinite(q).all() and q.min()>=0 and q.max()<=1.000001
            np.testing.assert_allclose(q.sum(1),1.,atol=2e-5,rtol=0.)
            out=C/f'prob_{split}_{role}_{sd}.npy'
            np.save(out,q);ip=out.with_suffix('.ids.npy');np.save(ip,ids)
            summary[f'{role}_{sd}']=dict(probs_sha=sha(out),id_sha=sha(ip),checkpoint=sha(path),rows=len(q),
                nonfinite=0,max_sum_diff=float(np.abs(q.sum(1)-1).max()),sec=time.monotonic()-started)
            print('Probabilities sealed',split,role,sd,len(q),flush=True)
    dump(C/(split+'_inference.json'),dict(selection=sha(C/(split+'_selection.json')),checkpoints=summary,
        raw_only=True,test_label_file_present=(C/'test_panel.npz').is_file()))
if __name__=='__main__':main(sys.argv[1])
