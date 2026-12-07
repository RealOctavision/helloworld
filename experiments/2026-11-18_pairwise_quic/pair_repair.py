"""Service-pair correction using changes in packet-position evidence."""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.model_selection import StratifiedGroupKFold
import torch
from torch import nn
from torch.nn import functional as F

C = 53
B = 49
POSITIONS = 30


def tokens(x):
    size = np.clip(x[:, 2], 1, 1500).astype('int32')
    direction = x[:, 1]
    return np.where(direction == 0, 0, 1 + (direction < 0) * 24 + size // 64).astype('uint8')


def head_fit(support, prior):
    h, z, y = (torch.from_numpy(support[k]) for k in ('h', 'z', 'y'))
    quota = np.bincount(y, minlength=C) + .1
    offset = torch.tensor(np.log((quota / quota.sum()) / prior), dtype=torch.float32)
    layer = nn.Linear(h.shape[1], C)
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)
    opt = torch.optim.AdamW(layer.parameters(), lr=.025, weight_decay=.05)
    gen = torch.Generator().manual_seed(97001)
    for _ in range(96):
        ids = torch.randint(len(y), (128,), generator=gen)
        v = layer(h[ids])
        loss = F.cross_entropy(z[ids] + v + offset, y[ids]) + .015*v.square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    def predict(query):
        with torch.no_grad():
            return query['z'] + .5 * layer(torch.from_numpy(query['h'])).numpy()
    return predict


def neighborhood(support, query, prior, k=16):
    # Both h arrays have L2 norm 4. Class quotas are reweighted to the January reference.
    y = support['y']
    q = np.bincount(y, minlength=C) + .1
    adj = np.log(prior / (q / q.sum()))
    ret = []
    for start in range(0, len(query['h']), 512):
        sim = (query['h'][start:start+512] @ support['h'].T)/16
        ids = np.argpartition(-sim, k-1, axis=1)[:, :k]
        s = np.take_along_axis(sim, ids, axis=1)
        w = np.exp(24*(s-s.max(axis=1, keepdims=True)))
        votes = np.full((len(s), C), .05, dtype='f4')
        np.add.at(votes, (np.arange(len(s))[:,None], y[ids]), w)
        ret.append(np.log(votes) + adj)
    return np.concatenate(ret)


def log_histogram(t, y):
    counts = np.stack([np.bincount(y*B+t[:,j], minlength=C*B).reshape(C,B)
                       for j in range(POSITIONS)], axis=1)
    # Back off to a shared per-position distribution. Prevent unlimited evidence from unseen sizes.
    bg = counts.sum(0) + 1
    bg = bg / bg.sum(1, keepdims=True)
    smoothed = counts + 8*bg[None] + .2
    return np.log(smoothed/smoothed.sum(2,keepdims=True)).astype('f4')


def evidence(t, now, old, a, b, use_shift):
    """For each observed token, compare how often it occurs in service a versus b."""
    position = np.arange(POSITIONS)
    current = (now[a] - now[b])[position, t]
    recent_evidence = np.clip(current, -4, 4)
    if not use_shift:
        return recent_evidence
    historical = (old[a] - old[b])[position, t]
    # "levels" is an equal-width control using the old contrast directly.
    second = historical if use_shift == "levels" else current - historical
    return np.column_stack([recent_evidence, np.clip(second, -4, 4)])


@dataclass
class Edge:
    a: int
    b: int
    coef: np.ndarray


class PairRepair:
    def __init__(self, support, old_support, prior, use_shift=True, use_edges=True):
        t,y,z = support['t'],support['y'],support['z']
        self.shift = use_shift
        self.old = log_histogram(old_support['t'],old_support['y'])
        self.now = log_histogram(t,y)
        pred = z.argmax(1)
        confusion = np.bincount(y*C+pred,minlength=C*C).reshape(C,C)
        rank = np.argsort(-z,axis=1)[:,:4]
        nearby = np.bincount((y[:,None]*C+rank).ravel(),minlength=C*C).reshape(C,C)
        # Hold identical signed 30-packet patterns together when fitting packet weights.
        group = np.ascontiguousarray(support['x'][:,1]*support['x'][:,2]).view('V'+str(POSITIONS*support['x'].dtype.itemsize)).ravel()
        _,g = np.unique(group,return_inverse=True)
        cv = list(StratifiedGroupKFold(n_splits=3,shuffle=True,random_state=341).split(t,y,g))
        folds = [(held,log_histogram(t[train],y[train])) for train,held in cv]
        self.edges = []
        count = np.bincount(y,minlength=C)+.1
        offset = np.log(count/prior)
        for a in range(C):
            for b in range(a+1,C):
                errs = confusion[a,b]+confusion[b,a]
                if use_edges and errs<2: continue
                if not use_edges and errs<2 and nearby[a,b]+nearby[b,a]<4: continue
                xx,yy,zz=[],[],[]
                for held,table in folds:
                    ix=held[(y[held]==a)|(y[held]==b)]
                    xx.append(evidence(t[ix],table,self.old,a,b,use_shift))
                    yy.append(y[ix]==a)
                    zz.append(z[ix,a]-z[ix,b]+offset[a]-offset[b])
                X=np.concatenate(xx).astype('f8')
                Y=np.concatenate(yy)
                Z=np.concatenate(zz)
                def objective(beta):
                    u=Z+X@beta
                    penalty=12
                    return (np.sum(np.logaddexp(0,u)-Y*u)+penalty*np.dot(beta,beta)/2,
                            X.T@(expit(u)-Y)+penalty*beta)
                fit=minimize(objective,np.zeros(X.shape[1]),jac=True,method='L-BFGS-B',options={'maxiter':60})
                self.edges.append(Edge(a,b,fit.x.astype('f4')))

    def predict(self, t, base, strength):
        # Compare every supported rival to the original leader; no iterative feedback.
        leading = base.argmax(axis=1)
        out = base.copy()
        for edge in self.edges:
            a, b = edge.a, edge.b
            rows = np.flatnonzero((leading == a) | (leading == b))
            if not len(rows):
                continue
            packet_evidence = evidence(t[rows], self.now, self.old, a, b, self.shift)
            change = np.clip(packet_evidence @ edge.coef, -8, 8)
            rival = np.where(leading[rows] == b, a, b)
            out[rows, rival] += strength * np.where(rival == a, change, -change)
        return out



def fit_packet_update(s,prior):
    # One discriminative set of packet weights per class (no pair selection or historical evidence).
    y=torch.from_numpy(s['y']); h=torch.from_numpy(s['h']);z=torch.from_numpy(s['z'])
    quota=np.bincount(s['y'],minlength=C)+.1
    offset=torch.tensor(np.log((quota/quota.sum())/prior),dtype=torch.float32)
    keys=lambda t:torch.as_tensor(t.astype('int64')+B*np.arange(30))
    ids=keys(s['t']); pk=nn.Embedding(30*B,C); other=nn.Linear(h.shape[1],C)
    for a in [pk.weight,other.weight,other.bias]:nn.init.zeros_(a)
    opt=torch.optim.AdamW(list(pk.parameters())+list(other.parameters()),lr=.025,weight_decay=.05)
    gen=torch.Generator().manual_seed(97001)
    for _ in range(96):
        ix=torch.randint(len(y),(128,),generator=gen)
        v=other(h[ix])+pk(ids[ix]).sum(1)/np.sqrt(30)
        loss=F.cross_entropy(z[ix]+v+offset,y[ix])+.015*v.square().mean()
        opt.zero_grad();loss.backward();opt.step()
    return PacketScores(other.weight.detach().numpy().copy(), other.bias.detach().numpy().copy(),
                        pk.weight.detach().numpy().reshape(30, B, C).copy())


@dataclass
class PacketScores:
    weight: np.ndarray
    bias: np.ndarray
    lookup: np.ndarray

    def predict(self, h, z, t):
        packet = np.zeros_like(z)
        for j in range(POSITIONS):
            packet += self.lookup[j, t[:, j]]
        return z + .5*(h @ self.weight.T + self.bias + packet / np.sqrt(np.float32(POSITIONS)))


@dataclass
class MonthlyUpdate:
    """Infer from the existing model's h (L2 norm 4), calibrated z, and first 30 raw PPI."""
    packet: PacketScores
    pairs: PairRepair
    strength: float

    def predict_logits(self, h, z, x):
        t = tokens(x)
        return self.pairs.predict(t,self.packet.predict(h,z,t),self.strength)

    def save(self, path):
        np.savez_compressed(path, weight=self.packet.weight, bias=self.packet.bias,
            lookup=self.packet.lookup, now=self.pairs.now, old=self.pairs.old, shift=self.pairs.shift,
            endpoints=np.array([(e.a,e.b) for e in self.pairs.edges],dtype="int16").reshape(-1,2),
            coef=np.array([e.coef for e in self.pairs.edges]), strength=self.strength)

    @classmethod
    def load(cls, path):
        with np.load(path,allow_pickle=False) as z:
            packet=PacketScores(z["weight"],z["bias"],z["lookup"])
            pairs=PairRepair.__new__(PairRepair)
            pairs.now, pairs.old, pairs.shift = z["now"], z["old"], z["shift"].item()
            pairs.edges=[Edge(int(a),int(b),w) for (a,b),w in zip(z["endpoints"],z["coef"])]
            return cls(packet,pairs,float(z["strength"]))
