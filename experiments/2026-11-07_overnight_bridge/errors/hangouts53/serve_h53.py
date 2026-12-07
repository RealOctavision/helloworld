"""Apply a locked guard to a current 53-way score and its aligned first-30 packets."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from expert import H,HERE,MODELS,SEEDS,alert,basics,joblib,make_features,np,outside,p,sha


class FrozenHangoutsRule:
    def __init__(self,model,seed,policy="guard",frequency_strict=True):
        if model not in MODELS or seed not in SEEDS:raise ValueError((model,seed))
        self.model=model;self.frequency_strict=frequency_strict
        lock=p.core.read(HERE/"selection.lock.json");self.rule=lock["models"][model][policy]
        self.expert=None
        if self.rule["kind"]!="raw":
            path=HERE/f"{self.rule['kind']}_{seed}.joblib"
            if sha(path)!=lock["files"][path.name]:raise ValueError("expert digest")
            self.expert=joblib.load(path)

    def from_scores(self,q,x):
        q=np.asarray(q);x=np.asarray(x)
        if q.shape!=(len(x),53) or x.shape!=(len(q),3,30):raise ValueError((q.shape,x.shape))
        base=q.argmax(1);out=outside(q,self.model,self.frequency_strict)
        if self.expert is None:return np.where(base==H,H,out)
        part=make_features(q,x,self.expert,self.rule["kind"])
        h=alert(part,self.expert,self.rule)
        return np.where(h,H,out)
