"""Original fit.calibrate with only the per-layer rank allocation held fixed."""
import numpy as np
import torch
from torch.nn import functional as F
from factor_model import CompactTC, layers, window
from fit import arrsha, teacher_outputs

def fixed_basis(outputs, ipt_n, fixed_ranks):
    ranks = dict(fixed_ranks)
    assert set(ranks) == {name for name, _, _, _ in layers()}
    count = sum(p.numel() for p in CompactTC(ranks, ipt_n).parameters())
    basis, retention = {}, {}
    for name, cin, cout, width in layers():
        assert 4 <= ranks[name] <= min(cin * width, cout)
        response = outputs[name].flatten(0, 1).double()
        response -= response.mean(0)
        energy, vectors = torch.linalg.eigh(response.T @ response)
        energy = energy.flip(0).clamp_min(0)
        normalized = (energy / energy.sum().clamp_min(1e-20)).tolist()
        basis[name] = vectors.flip(1)
        retention[name] = sum(normalized[:ranks[name]])
    return ranks, basis, count, retention


@torch.no_grad()
def calibrate(teacher,x,y,seed,fixed_ranks):
    rng=np.random.default_rng(20261106+seed)
    ix=np.concatenate([rng.choice(np.flatnonzero(y.numpy()==c),32,replace=False) for c in range(20)])
    raw=x[ix]
    targets,ref=teacher_outputs(teacher,raw)
    bk=teacher.backbone
    ranks,basis,count,retention=fixed_basis(targets,len(bk.ipt_bins),fixed_ranks)
    compact=CompactTC(ranks,len(bk.ipt_bins))
    n=sum(p.numel() for p in compact.parameters()); assert n==count and n<=139118
    compact.ipt_bins.copy_(bk.ipt_bins)
    compact.packet_ipt.weight.copy_(bk.packet_ipt_nn_embedding.weight)
    compact.p.copy_(bk.cnn_ppi_global_pool[0].p.squeeze())
    compact.head.load_state_dict(teacher.head.state_dict())
    emb=bk.packet_size_nn_embedding.weight.double()
    freq=torch.bincount(x[:,2].long().flatten(),minlength=1501).double()+1
    _,_,vt=torch.linalg.svd(emb*freq.sqrt()[:,None],full_matrices=False)
    direction=vt[:10,:].T
    compact.packet_size.weight.copy_((emb @ direction).float())
    compact.size_up.weight.copy_(direction.float())
    h=compact.embed(raw)
    def fit_layer(name,z):
        pair=compact.parts[name]
        # Centering permits each factorized transform's intercept to absorb frozen BN offsets.
        a=window(z,pair.k).flatten(0,1).double()
        original=targets.pop(name).flatten(0,1).double()
        am=a.mean(0);ym=original.mean(0)
        a-=am
        directions=basis[name][:,:ranks[name]]
        projected=(original-ym)@directions
        cov=a.T@a
        cov.diagonal().add_(.001*cov.diagonal().mean().clamp_min(1e-12))
        beta=torch.linalg.solve(cov,a.T@projected)
        bias=ym-(am@beta)@directions.T
        pair.first.weight.copy_(beta.T.float())
        pair.last.weight.copy_(directions.float())
        pair.last.bias.copy_(bias.float())
        return pair(z)
    for i in range(4):
        skip=fit_layer(f"b{i}_skip",h)
        v=F.relu(fit_layer(f"b{i}_one",h))
        v=F.relu(fit_layer(f"b{i}_wide",v))
        h=F.relu(skip+fit_layer(f"b{i}_out",v))
    out=compact(raw); assert torch.isfinite(out).all()
    info=dict(n_params=n,ranks=ranks,calibration_output_energy_retained=retention,
        calibration_logit_rmse=float((ref-out).square().mean().sqrt()),
        calibration_teacher_agreement=float((ref.argmax(1)==out.argmax(1)).float().mean()),
        calibration_index_sha256=arrsha(ix),calibration_count=len(ix))
    return compact,info
