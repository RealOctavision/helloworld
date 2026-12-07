"""Distill the final four-candidate classifier with matched original/mixed teacher controls."""
import json
import sys
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy.special import logsumexp
from threadpoolctl import threadpool_limits
from models import HERE, DATA, setup, stats69, forward_neural
from forest import ForestStudent, encode
from learn import measure
from motifs import pattern
from classify import ApplicationClassifier
from rerank import candidates, shape_features


def student_features(x, stats, base):
    direction, size, ipt = x[:, 1], x[:, 2], x[:, 0]
    parts = [base / 6, stats]
    for sign in (1, -1):
        for i in (0, 10, 20):
            mask = direction[:, i:i+10] == sign
            volume = size[:, i:i+10] * mask
            gap = ipt[:, i:i+10] * mask
            parts.extend([mask.sum(1, keepdim=True) / 10, gap.sum(1, keepdim=True).log1p() / 10,
                          gap.amax(1, keepdim=True).log1p() / 10, volume.sum(1, keepdim=True).log1p() / 10,
                          (volume >= 1100).sum(1, keepdim=True) / 10])
    return torch.cat(parts, 1)


class StudentHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(152), nn.Linear(152, 128), nn.SiLU(), nn.Linear(128, 53))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, features):
        return self.net(features)


def target_scores(z, v, n, shape, primary):
    weighted = .85*z + .15*v
    out = weighted.copy()
    a, ix, ids, features, pri = candidates(z, v, n, shape, primary.refs, primary.variant)
    if len(ix):
        raw = primary.ranker.decision_function(features).reshape(-1, 4)
        score = (1-primary.option["mix"])*pri + primary.option["mix"]*raw - primary.option["tilt"]*primary.lp[ids]
        values = weighted[ix[:, None], ids]
        out[ix[:, None], ids] = score - logsumexp(score, axis=1, keepdims=True) + logsumexp(values, axis=1, keepdims=True)
        winner = ids[np.arange(len(ix)), score.argmax(1)]
        # The production rule restricts ambiguous flows to these four labels.
        out[ix, winner] = np.maximum(out[ix, winner], out[ix].max(1) + .0001)
        a[ix] = winner
    assert np.array_equal(out.argmax(1), a)
    return weighted, out


def hashes(x, ids):
    return np.concatenate([pattern(x[i]) for i in np.array_split(ids, max(1, len(ids)//4096))])


@torch.inference_mode()
def prepare():
    primary = ApplicationClassifier()
    base = primary.team
    ck = torch.load(HERE / "runs/forest_bins.pt", weights_only=True, map_location="cpu")
    forest = ForestStudent(True).eval()
    forest.load_state_dict(ck["state"])
    knots = ck["knots"].numpy()
    src = DATA / "selection"
    xx, ss, ee, yy = [np.load(src/(k+".npy"), mmap_mode="r") for k in ("X","s","extra","y")]
    public = np.load(DATA / "v2/selection_logits.npy", mmap_mode="r")
    rng = np.random.default_rng(41139)
    pool = np.sort(rng.choice(len(xx), min(850000,len(xx)), replace=False))
    key = hashes(xx,pool)
    used = hashes(xx,np.load(HERE/"cache/adapt/ix.npy"))
    eligible = (key%5<3) & ~np.isin(key,used)
    ids = np.sort(rng.choice(pool[eligible],220000,replace=False))
    valid = np.load(HERE/"cache/valid/ix.npy")[::2]
    assert not np.intersect1d(ids,valid).size
    for split, indices in (("train",ids),("valid",valid)):
        folder = HERE / "cache" / ("rank_student_"+split)
        folder.mkdir(exist_ok=True)
        np.save(folder/"ix.npy",indices)
        stores = {}
        for start in range(0,len(indices),1024):
            rows = indices[start:start+1024]
            x, s, e = xx[rows].astype("f4"), ss[rows], ee[rows]
            f = stats69(s,"with_ipt")
            xt, st = torch.from_numpy(x), torch.from_numpy(f)
            neural = np.concatenate([forward_neural(base.cnn,xt[j:j+512],s[j:j+512]).numpy() for j in range(0,len(x),512)])
            length = (x[:,1]!=0).sum(1)
            bias = base.bias[np.searchsorted(base.bounds,length)].astype("f4")
            tree = base.tree.inplace_predict(f,predict_type="margin")
            z = .75*neural + .25*tree + bias
            v = public[rows] + primary.bias[np.searchsorted(primary.bounds,length)]
            gz = forest(st,torch.from_numpy(encode(f,knots))).numpy()
            small = .75*neural + .25*gz + bias
            feats = student_features(xt,st,torch.from_numpy(small)).numpy()
            batch = dict(b=small,f=feats)
            if split=="train":
                mixed, target = target_scores(z,v,neural+bias,shape_features(x,s,e),primary)
                batch.update(original=z,mixed=mixed,rerank=target)
            else:
                batch["y"]=yy[rows]
            for k, a in batch.items():
                if k not in stores:
                    stores[k] = np.lib.format.open_memmap(folder/(k+".npy"),mode="w+",dtype=a.dtype,shape=(len(indices),*a.shape[1:]))
                stores[k][start:start+len(rows)] = a
        for store in stores.values():
            store.flush()
        (folder/"ready.json").write_text(json.dumps({"rows":len(indices),"teacher":"frozen four-candidate accuracy model"}))
        print("prepared",split,len(indices),flush=True)


def fit(name):
    def data(part,k):
        path = HERE / "cache" / ("rank_student_"+part)
        assert (path / "ready.json").exists()
        return torch.from_numpy(np.load(path/(k+".npy")))
    b, f, t = (data("train",k) for k in ("b","f",name))
    bv, fv, y = (data("valid",k) for k in ("b","f","y"))
    torch.manual_seed(4562)
    net = StudentHead()
    opt = torch.optim.AdamW(net.parameters(),lr=.0013,weight_decay=.004)
    g = torch.Generator().manual_seed(73011)
    soft = (t/2).softmax(1)
    hard = t.argmax(1)
    lp = torch.from_numpy(np.log(np.load(HERE/"cache/adapt/eligible_prior.npy")+1).astype("f4"))
    lp -= lp.mean()
    for epoch in range(18):
        for group in opt.param_groups:
            group["lr"] = .0013*(.15 + .85*(1+np.cos(epoch*np.pi/18))/2)
        for ix in torch.randperm(len(t),generator=g).split(768):
            out = b[ix]+net(f[ix])
            distill = -4*(soft[ix]*(out/2).log_softmax(1)).sum(1).mean()
            loss = .65*distill + .35*F.cross_entropy(out,hard[ix])
            opt.zero_grad();loss.backward();opt.step()
    with torch.no_grad():
        delta = torch.cat([net(batch) for batch in fv.split(2048)])
    choices = []
    for mix in (0,.25,.5,.75,1,1.25):
        for alpha in (-.15,0,.15):
            r = measure(y,(bv+mix*delta-alpha*lp).argmax(1))
            choices.append(dict(mix=mix,alpha=alpha,accuracy=r["accuracy"],macro_f1=r["macro_f1"]))
    arms = {m:max(choices,key=lambda a:a[m]) for m in ("accuracy","macro_f1")}
    torch.save(dict(state=net.state_dict(),arms=arms,lp=lp),HERE/"runs"/("rank_student_"+name+".pt"))
    (HERE/"runs"/("rank_student_"+name+".json")).write_text(json.dumps(arms,indent=2))
    print(name,arms,flush=True)


if __name__=="__main__":
    setup(3)
    with threadpool_limits(limits=3):
        for stage in sys.argv[1:]:
            prepare() if stage=="prepare" else fit(stage)
