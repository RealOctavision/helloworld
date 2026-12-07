"""Verify every source BatchNorm's affine+running-state evaluation on January rows."""
import numpy as np
import torch
from fit import HERE, CPROOT, load_config, read_split, make_model, arrsha, sha, write
from factor_model import load_compact


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    cfg=load_config()
    groups={}
    for seed in range(201,206):
        cp=CPROOT/f"M2_s{seed}_n200/best.pt"
        source=make_model("M2",20,seed,cfg,load_pretrained=False)
        source.load_state_dict(torch.load(cp,map_location="cpu",weights_only=True)["model"]);source.eval()
        d=read_split("google_included20",f"main_seed{seed}",200)
        indices=np.concatenate([np.flatnonzero(d["y"]==k)[:2] for k in range(20)])
        row={};handles=[]
        def recorder(name):
            def observe(mod,args,result):
                raw=args[0]
                slope=mod.weight/torch.sqrt(mod.running_var+mod.eps)
                intercept=mod.bias-mod.running_mean*slope
                explicit=raw*slope[None,:,None]+intercept[None,:,None]
                error=(result-explicit).abs().max().item()
                assert error < 1e-3 and not mod.training and mod.affine and mod.track_running_stats
                for tensor in mod.state_dict().values(): assert torch.isfinite(tensor).all()
                row[name]=dict(channels=mod.num_features,eps=mod.eps,supplied_states=list(mod.state_dict()),
                    state_sha256={k:arrsha(v.cpu().numpy()) for k,v in mod.state_dict().items()},
                    january_affine_replay_max_abs_error=error)
            return observe
        for name,mod in source.named_modules():
            if isinstance(mod,torch.nn.modules.batchnorm._BatchNorm):
                handles.append(mod.register_forward_hook(recorder(name)))
        source(torch.from_numpy(d["X"][indices]).float())
        for h in handles:h.remove()
        assert len(handles)==len(row)==16
        compact=load_compact(HERE/"runs"/f"s{seed}"/"D_KD.pt")
        assert all(not isinstance(m,torch.nn.modules.batchnorm._BatchNorm) for m in compact.modules())
        groups[str(seed)]=dict(source_checkpoint_sha256=sha(cp),january_rows=len(indices),bn_layers=row,
            separate_batch_norms_in_deployed_model=0)
    write(HERE/"bn_state_audit.json",dict(teacher_states=groups,
        interpretation="Frozen teacher normalization is exactly affine; low-rank fitted factors approximate the teacher's post-BN targets and have their own free bias. No batch-normalization state is needed in the student at inference."))
if __name__=="__main__":main()
