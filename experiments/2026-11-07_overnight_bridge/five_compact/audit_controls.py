"""Check loaded BN statistics, direct SVD scope, and pairing against independent 3-block runs."""
import csv
from compress import *
def main():
    m.setup()
    q.read(HERE/"weights_lock.json")
    rows=[];subjects=[]
    for seed in SEEDS:
        cell=paired.cell_path(KEY,seed);adapt=torch.load(cell/"single.pt",map_location="cpu",weights_only=True)
        folder=HERE/f"s{seed}"
        for arch in STRUCTURES:
            torch.manual_seed(seed+50197);init,_=build(arch,adapt,svd=True)
            initial=init.state_dict();bn=[k for k in initial if k.endswith(("running_mean","running_var","num_batches_tracked"))]
            assert bn
            for objective in ("CE","KD"):
                arm=f"{arch}_{objective}";r=q.read(folder/f"{arm}.json")
                observed=torch.load(folder/f"{arm}.pt",map_location="cpu",weights_only=True)
                parent=q.read(PAIR/f"{KEY}_s{seed}/adapted_{objective}.json")
                ctl={f:r[f]==parent[f] for f in ("rows","steps","ids","sampling","target_dual","target_single","final_rng")}
                assert all(ctl.values())
                assert r["initial"]==paired.tensors_digest(initial)
                bn_change=sum(not torch.equal(observed[k],initial[k]) for k in bn)
                assert bn_change==0
                rows.append(dict(seed=seed,arm=arm,bn_tensors=len(bn),changed_BN=bn_change,
                                 source_encoder=q.sha(cell/"single.pt"),source_head=q.sha(cell/"global_raw_temporal.pt"),
                                 **ctl,readout_init=r["readout_init"],actual_target=r["target_dual"]))
        old=torch.load(PAIR/f"{KEY}_s{seed}/adapted_KD.pt",weights_only=True,map_location="cpu")
        direct_state=torch.load(folder/"rank72_direct.pt",weights_only=True,map_location="cpu")
        layer="encoder.cnn_ppi.2.downsample.1"
        a=layer+".weight";newa=layer+".0.weight";newb=layer+".1.weight"
        unchanged=set(old)-{a};assert unchanged==(set(direct_state)-{newa,newb})
        assert all(torch.equal(old[k],direct_state[k]) for k in unchanged)
        prior=old[a][:,:,0].double();recon=direct_state[newb][:,:,0].double()@direct_state[newa][:,:,0].double()
        sv=torch.linalg.svdvals(prior);err=float((prior-recon).norm()/prior.norm())
        assert abs(err-float(sv[72:].norm()/sv.norm()))<1e-8
        subjects.append(dict(seed=seed,untouched_state_tensors=len(unchanged),direct_SVD_relative_error=err,
                             numerical_rank=int(torch.linalg.matrix_rank(recon,rtol=1e-8)),source=q.sha(PAIR/f"{KEY}_s{seed}/adapted_KD.pt")))
    assert len({r["source_encoder"] for r in rows})==5 and len({r["source_head"] for r in rows})==5
    assert all(s["numerical_rank"]==72 for s in subjects)
    for f,arr in (("paired_training_controls.csv",rows),("direct_svd_controls.csv",subjects)):
        with (HERE/f).open("w",newline="") as handle:
            w=csv.DictWriter(handle,fieldnames=arr[0]);w.writeheader();w.writerows(arr)
if __name__=="__main__":main()
