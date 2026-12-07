"""External 5-service QUIC replication on the project's prior scripted/human split."""
import csv,hashlib,json,math,time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from benchmark import HERE,core,make,macro
from features import packet_features
U=HERE.parent/"2026-11-15_external_datasets/ucd"
OUT=HERE/"ucd";OUT.mkdir(exist_ok=True)
def data(p):
    with np.load(p) as z:return torch.from_numpy(z["X"].astype("f4")),torch.from_numpy(z["y"].astype("i8"))
@torch.inference_mode()
def pred(m,x,device):
    m.eval()
    return torch.cat([m(t.to(device)).cpu() for t in x.split(512)])
def run():
    import lightgbm as lgb
    core.setup(2);device="mps" if torch.backends.mps.is_available() else "cpu"
    vx,vy=data(U/"bundle/validation.npz");tx,ty=data(U/"test_human.npz")
    rows=[]
    for seed in (701,702):
        x,y=data(U/"bundle"/f"train_s{seed}.npz")
        for kind in ("author_ft","position","lgb_packet"):
            if kind=="lgb_packet":
                feat=lambda x:packet_features(x.numpy(),"with_ipt")
                m=lgb.LGBMClassifier(n_estimators=100,learning_rate=.08,num_leaves=15,n_jobs=2,verbosity=-1,random_state=seed).fit(feat(x),y.numpy())
                best=max((macro(vy.numpy(),m.predict(feat(vx),num_iteration=n),5),-n) for n in (25,60,100))
                q=m.predict(feat(tx),num_iteration=-best[1]);step=-best[1];valid=best[0]
            else:
                m=make(kind,5,seed).to(device);opt=torch.optim.AdamW(m.parameters(),lr=.0001,weight_decay=.0001);g=torch.Generator().manual_seed(seed+40000)
                torch.manual_seed(seed+30000);best=(-1,-1e9);order=hashlib.sha256()
                for i in range(2000):
                    m.train()
                    for layer in m.modules():
                        if isinstance(layer,nn.modules.batchnorm._BatchNorm):layer.eval()
                    ix=torch.randint(len(y),(64,),generator=g);order.update(ix.numpy().tobytes())
                    rate=(i+1)/200 if i<200 else .5*(1+math.cos(math.pi*(i-200)/1800))
                    opt.param_groups[0]["lr"]=.0001*rate
                    loss=F.cross_entropy(m(x[ix].to(device)),y[ix].to(device))
                    opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(m.parameters(),5);opt.step()
                    if (i+1)%40==0:
                        z=pred(m,vx,device);key=(macro(vy.numpy(),z.argmax(1).numpy(),5),-F.cross_entropy(z,vy).item())
                        if key>best:
                            best=key;step=i+1;torch.save(m.state_dict(),OUT/f"{kind}_{seed}.pt")
                prev=json.loads((U/f"training/with_ipt_s{seed}/metrics.json").read_text())
                assert order.hexdigest()==prev["batch_order_sha256"]
                m.load_state_dict(torch.load(OUT/f"{kind}_{seed}.pt",weights_only=True,map_location="cpu"))
                q=pred(m,tx,device).argmax(1).numpy();valid=best[0]
            np.save(OUT/f"{kind}_{seed}.npy",q)
            r=dict(method=kind,seed=seed,step=step,source_validation_f1=float(valid),human_f1=float(macro(ty.numpy(),q,5)),human_accuracy=float((ty.numpy()==q).mean()))
            rows.append(r);print(r,flush=True)
            (OUT/"results.json").write_text(json.dumps(rows,indent=2))
if __name__=="__main__":run()
