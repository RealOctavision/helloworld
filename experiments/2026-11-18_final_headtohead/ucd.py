"""Matched frozen-encoder comparisons on both original UC Davis target splits."""
from pathlib import Path
import copy, hashlib, json, sys, zipfile
import numpy as np
import torch
from torch import nn
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, f1_score

H = Path(__file__).resolve().parent
ROOT = H.parents[1]
BUNDLE = H.parent / "2026-11-15_weak8_colab/model_bundle"
OLD = ROOT / "side_experiments/2026-11-05_all_services/benchmark"
ENC = ROOT / "side_experiments/2026-11-06_overnight53/flowclip/stage24k_v1/ssl"
U = H.parent / "2026-11-15_external_datasets"
OUT = H / "ucd"
sys.path[:0] = [str(BUNDLE), str(OLD)]
from context_model import ContextClassifier
from flowclip_models import TrafficEncoder

def dataset():
    with np.load(U / "ucd/all.npz") as archive:
        rows = list(zip(archive["source"], archive["name"], archive["app"], archive["id"], archive["X"]))
    rejected = json.loads((U / "ucd/audit.json").read_text())["rejected"]
    with zipfile.ZipFile(U / "discovery/ucd_pretraining.zip") as z:
        for source, name, reason in rejected:
            assert source == "pretrain"
            data = z.read(name)
            a = np.loadtxt(data.splitlines()[:30])
            assert a.shape == (30, 4) and a[:, 2].max() <= 1500
            t = np.maximum.accumulate(a[:, 1])
            assert np.max(t - a[:, 1]) < .001
            x = np.stack([np.diff(t, prepend=t[0])*1000, 2*a[:, 3]-1, a[:, 2]])
            rows.append((source, name, name.split("/")[1], hashlib.sha256(data).hexdigest(), x))
    source, name, app, ids, samples = zip(*sorted(rows, key=lambda r: (r[0], r[1])))
    labels, y = np.unique(app, return_inverse=True)
    src = np.array(source)
    train, val = train_test_split(np.flatnonzero(src == "pretrain"), test_size=.1,
                                  random_state=42, stratify=y[src == "pretrain"])
    splits = dict(train=train, val=val, human=np.flatnonzero(src == "human"), script=np.flatnonzero(src == "script"))
    assert [len(a) for a in splits.values()] == [5795,644,83,150]
    ids = np.array(ids)
    for key in ["human", "script"]:
        assert not np.intersect1d(ids[splits[key]], ids[train]).size
    np.savez(OUT / "splits.npz", id=ids, name=name, y=y, **splits)
    return torch.from_numpy(np.stack(samples).astype("f4")), torch.from_numpy(y), splits, list(labels)

@torch.inference_mode()
def extract(name, x):
    if name == "team":
        path = BUNDLE / "assets/context_stats_with_ipt.pt"
        expected = json.loads((BUNDLE/"manifest.json").read_text())["models"]["whole_flow_with_ipt"]["cnn_sha256"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == expected
        ck = torch.load(path, map_location="cpu", weights_only=True)
        model = ContextClassifier(ck["config"], "with_ipt")
        model.load_state_dict(ck["state"])
        model.eval()
        encode = model.base.features
    else:
        path = ENC / f"encoder_s{name[-3:]}_pre24000.pt"
        model = TrafficEncoder()
        model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu")["encoder"])
        encode = model.eval()
    return torch.cat([encode(part) for part in x.split(128)]), hashlib.sha256(path.read_bytes()).hexdigest()

def probe(f, y, splits, name, seed):
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    head = nn.Linear(f.shape[1], 5)
    opt = torch.optim.AdamW(head.parameters(), lr=.0003, weight_decay=.01)
    train, val = splits["train"], splits["val"]
    best = float("inf")
    for epoch in range(1, 2501):
        for ix in torch.randperm(len(train), generator=g).split(1024):
            rows = train[ix.numpy()]
            loss = nn.functional.cross_entropy(head(f[rows]), y[rows])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        with torch.no_grad():
            valid = nn.functional.cross_entropy(head(f[val]), y[val]).item()
        if valid < best:
            best, at, state = valid, epoch, copy.deepcopy(head.state_dict())
        if epoch - at >= 10:
            break
    head.load_state_dict(state)
    out = dict(model=name, seed=seed, epoch=at, val_loss=best)
    preds = {}
    for key in ["human", "script"]:
        idx = splits[key]
        pred = head(f[idx]).detach().argmax(1).numpy()
        preds[key] = pred
        out[key] = dict(f1=float(f1_score(y[idx],pred,average="macro")), accuracy=float((y[idx].numpy()==pred).mean()),
                        confusion=confusion_matrix(y[idx],pred,labels=range(5)).tolist())
    np.savez(OUT/f"{name}_seed{seed}.npz", **preds)
    return out

def main():
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(3)
    x,y,splits,labels=dataset()
    rows=[]
    for name in ["team","flowclip501","flowclip502"]:
        f, sha=extract(name,x)
        assert torch.isfinite(f).all()
        f=f.clone()
        for seed in range(3):
            row=probe(f,y,splits,name,seed)
            row["encoder_sha256"]=sha
            rows.append(row)
            print(name,seed,row["epoch"],row["human"]["f1"],row["script"]["f1"],flush=True)
            (OUT/"results.json").write_text(json.dumps(dict(classes=labels, runs=rows),indent=2))
if __name__=="__main__":
    main()
