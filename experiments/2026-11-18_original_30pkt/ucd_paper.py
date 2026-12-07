"""Replay the published UC Davis nearest-neighbour transfer evaluation on tcbench v3."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from cesnet_models.models import Model_30pktTCNET_256_Weights as Weights
from sklearn.model_selection import train_test_split
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
REMOTE = HERE.parent / "2026-11-18_report_followup/remote"
sys.path.insert(0, str(REMOTE))
import core

def load_rows(path, partition):
    keys = ["row_id", "app", "partition", "timetofirst", "pkts_size", "pkts_dir"]
    x, labels, ids = [], [], []
    for batch in pq.ParquetFile(path).iter_batches(columns=keys, batch_size=64):
        for i, p in enumerate(batch.column(2).to_pylist()):
            if partition is not None and p != partition:
                continue
            times, sizes, directions = (np.array(batch.column(j)[i].values[:30]) for j in (3,4,5))
            times = np.rint(1000 * np.diff(times, prepend=0))
            times[0] = 0
            row = np.zeros((3,30), dtype="float32")
            row[:, :len(sizes)] = np.stack([times, np.where(directions == 0, -1, 1), sizes])
            x.append(row)
            labels.append(batch.column(1)[i].as_py())
            ids.append(batch.column(0)[i].as_py())
    return np.stack(x), np.array(labels), np.array(ids)

def public_checkpoint():
    m = core.model_30pktTCNET_256(weights=None)
    state = torch.load(core.PUBLIC, map_location="cpu", weights_only=True)
    state.pop("arcface_module.W", None)
    m.load_state_dict(state)
    bb = m.backbone_model
    counts = bb.psizes_hist.detach().flatten().numpy()
    with torch.no_grad():
        table = bb.packet_size_nn_embedding.weight
        seen = np.flatnonzero((counts >= 1) & (np.arange(len(counts)) >= 1250))
        for i in np.flatnonzero(counts < 1):
            if i < 100:
                table[i].copy_(table[0])
            elif i >= 1250:
                table[i].copy_(table[seen[np.argmin(np.abs(seen-i))]])
    return m.eval()

@torch.inference_mode()
def encode(x):
    m = public_checkpoint()
    bb = m.backbone_model
    bb.mlp_shared = nn.Identity()
    bb.save_psizes_hist = False
    saved = []
    hook = bb.cnn_ppi.register_forward_hook(lambda _, args, y: saved.append(y))
    vectors = {"author_gem": [], "same_weights_three_regions": []}
    for xx in x.split(96):
        global_repr = bb.forward_features(xx,None)
        position = torch.cat((global_repr,F.adaptive_avg_pool1d(saved.pop(),3).flatten(1)),1)
        for key, val in zip(vectors,(global_repr,position)):
            vectors[key].append(F.normalize(val))
    hook.remove()
    # Same trained team encoder as the final 53-service system, with its first-30 readout.
    bundle = HERE.parent / "2026-11-15_weak8_colab/model_bundle"
    checkpoint = bundle / "assets/context_stats_with_ipt.pt"
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == json.loads((bundle/"manifest.json").read_text())["models"]["whole_flow_with_ipt"]["cnn_sha256"]
    from context_model import ContextClassifier
    ck = torch.load(checkpoint, weights_only=True, map_location="cpu")
    joint = ContextClassifier(ck["config"],"with_ipt")
    joint.load_state_dict(ck["state"])
    joint.eval()
    vectors["team_53_trained"] = [F.normalize(joint.base.features(xx)) for xx in x.split(96)]
    return {k:torch.cat(v) for k,v in vectors.items()}

def main(base):
    core.setup(4)
    files = [base/"ucdavis-icdm19.parquet"] + [base/"imc23"/f"test_split_{s}.parquet" for s in ("human","script")]
    rows = [load_rows(f, "pretraining" if i==0 else None) for i,f in enumerate(files)]
    x,y,ids = [np.concatenate(c) for c in zip(*rows)]
    assert [len(r[0]) for r in rows] == [6439,83,150] and len(np.unique(ids)) == len(ids)
    vectors = encode(torch.tensor(Weights.DEFAULT.value.transforms["ppi_transform"](x)))
    scores, preds = [], {}
    paper_reference = {"human":0.8481927710843374,"script":1.0}
    # The authors' results JSON contains split IDs 0..4 twice; a deterministic kNN needs each once.
    for split in range(5):
        tr, va = train_test_split(np.arange(6439),test_size=0.2,random_state=42+split,stratify=y[:6439])
        preds[f"train_{split}"] = ids[tr]
        for key, matrix in vectors.items():
            for group, ix in (("human",np.arange(6439,6522)),("script",np.arange(6522,6672))):
                rank = (matrix[ix] @ matrix[tr].T).argmax(1).numpy()
                pred = y[tr[rank]]
                preds[f"{key}_{group}_{split}"] = pred
                scores.append(dict(split=split, model=key, test=group, correct=int(sum(pred==y[ix])), n=len(ix), accuracy=float(np.mean(pred==y[ix]))))
    for group,r in zip(("human","script"), rows[1:]):
        preds[f"truth_{group}"] = r[1]
    out = {"runs":scores,"author_published_accuracy":paper_reference,"mean_accuracy":{}}
    for key in vectors:
        out["mean_accuracy"][key] = {g:float(np.mean([s["accuracy"] for s in scores if s["model"]==key and s["test"]==g])) for g in paper_reference}
    out["weights_sha256"] = hashlib.sha256(core.PUBLIC.read_bytes()).hexdigest()
    np.savez_compressed(HERE/"ucd_predictions.npz",**preds)
    core.dump(HERE/"ucd_results.json",out)
    print(out["mean_accuracy"], flush=True)

if __name__=="__main__":
    arg=argparse.ArgumentParser();arg.add_argument("parquet_dir",type=Path);main(arg.parse_args().parquet_dir)
