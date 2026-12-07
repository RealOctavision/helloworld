"""Read-only serving bridge. No evaluation labels, probability files or test metrics are loaded."""
import json
import sys
from pathlib import Path
import numpy as np
import torch
THIS=Path(__file__).resolve().parent
for p in (THIS,THIS/"bounded"):
    if str(p) not in sys.path:sys.path.insert(0,str(p))
from assets import MODELS, SEEDS, feature_block, replay, sha
from models import OUTSIDE,TARGETS,general,logq,margins,target_rule
from residual import Corrector,full,gate_parts,gated


def load_frozen_base(model="teacher",seed=301):
    if model not in MODELS or seed not in SEEDS:raise ValueError((model,seed))
    return replay.Teacher("mixed20",seed) if model=="teacher" else replay.Student("mixed20",seed,"prefix3")


class FrozenDecision:
    """Input integer/float canonical PPI [N,3,30], native class order from assets.CLASSES."""
    def __init__(self,model="teacher",seed=301,phase="primary",policy="macro",base=None):
        self.model=model;self.seed=seed;self.phase=phase
        self.base=base
        if model not in MODELS or seed not in SEEDS:raise ValueError((model,seed))
        if phase not in ("primary","bounded"):raise ValueError(phase)
        root=THIS if phase=="primary" else THIS/"bounded"
        lock=json.loads((root/"selection.lock.json").read_text())
        self.spec=lock["models"][model]["recipes"][policy] if phase=="primary" else lock["models"][model][policy]
        self.raw=(self.spec=="raw") if phase=="primary" else self.spec["kind"]=="raw"
        self.extra_params=0
        self.needs_packets=False
        if self.raw:return
        if phase=="primary":
            path=THIS/"deploy"/f"{model}_{seed}_{policy}.joblib"
            checks=json.loads((THIS/"deploy/receipt.json").read_text())
            if sha(path)!=checks["files"][path.name]:raise ValueError("deployment digest")
            import joblib
            self.pack=joblib.load(path)
            self.needs_packets=self.pack["cfg"] is not None
            self.extra_params=self.pack["count_scalars"]
        else:
            r=self.spec
            path=root/f"checkpoints/{model}_{seed}_{r['scope']}_{r['features']}.pt"
            if sha(path)!=lock["files"][str(path.relative_to(root))]:raise ValueError("bounded model digest")
            t=torch.load(path,map_location="cpu",weights_only=True)
            self.mu=t["mu"];self.sd=t["sd"];self.net=Corrector(len(self.mu)).eval();self.net.load_state_dict(t["model"])
            self.lp=np.array(lock["log_prior"],dtype="f4")
            self.needs_packets=r["features"]=="packet";self.extra_params=t["count"]

    @torch.inference_mode()
    def from_scores(self,q,x=None):
        q=np.asarray(q,dtype="f4")
        if q.ndim!=2 or q.shape[1]!=20:raise ValueError(q.shape)
        if self.raw:return q.argmax(1)
        if self.needs_packets and (x is None or len(q)!=len(x)):raise ValueError("aligned packets required")
        h=feature_block(np.asarray(x)) if self.needs_packets else None
        if self.phase=="primary":
            r=self.pack["cfg"]
            u=general(q,self.pack["general"],self.pack["base"])
            if r is None:return u.argmax(1)
            f=np.column_stack([logq(q),h])
            s=np.column_stack([self.pack["bins"][k].decision_function(f) for k in TARGETS]).astype("f4")
            return target_rule(u,s,q,r["alpha"],r["fixed"],r["union"])
        r=self.spec
        orig=logq(q)
        x=torch.from_numpy(np.column_stack([orig,h]) if h is not None else orig)
        corr=self.net(torch.clamp((x-self.mu)/self.sd,-12,12)).numpy()
        z=orig+r["alpha"]*corr
        if r["kind"]=="full":return full(z,self.lp,r["g"])
        return gated(gate_parts(q,z,self.lp,r["g"],r["tg"],r["outgap"]),r["veto"],r["rescue"])

    def predict(self,x):
        if self.base is None:self.base=load_frozen_base(self.model,self.seed)
        x=np.asarray(x,dtype="f4")
        return np.concatenate([self.from_scores(self.base.prob(a),a) for a in np.array_split(x,max(1,(len(x)+511)//512))])
