"""Matched-budget tuning of the last packet block and both existing output heads."""
import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from probe import HERE, SEEDS, day_counts
from compare import CACHE, R, load, prior, score
from pair_repair import C, PairRepair, fit_packet_update

sys.path.insert(0, str(R.parent.resolve()))
from context_model import ContextClassifier
from core import setup


def network(seed):
    ck = torch.load(R / seed / "past/whole/model.pt", weights_only=True, map_location="cpu")
    model = ContextClassifier(ck["config"], "with_ipt")
    model.load_state_dict(ck["state"])
    return model.eval()


def neural(model, packet_features, metadata):
    both = torch.cat([model.packet(packet_features), metadata], dim=1)
    return model.base.head(packet_features) + model.residual(both)


@torch.no_grad()
def fixed_inputs(model, rows):
    """Recover the exact frozen metadata projection from the cached normalized pair.

    The source saves h=4*(packet,metadata)/||(packet,metadata)||. The unchanged
    initial packet projection supplies its scale. Only the metadata half stays
    constant on updating the network. The residual offset retains tree and bias.
    """
    x = torch.tensor(rows["x"], dtype=torch.float32)
    h = torch.from_numpy(rows["h"])
    z = torch.from_numpy(rows["z"])
    metas, offsets = [], []
    for start in range(0, len(x), 256):
        sl = slice(start, start + 256)
        features = model.base.features(x[sl])
        packet = model.packet(features)
        packet_h, metadata_h = h[sl].chunk(2, dim=1)
        assert torch.all(packet_h.norm(dim=1) > 0)
        scale = packet.norm(dim=1, keepdim=True) / packet_h.norm(dim=1, keepdim=True)
        torch.testing.assert_close(packet_h * scale, packet, atol=1e-4, rtol=1e-4)
        meta = metadata_h * scale
        metas.append(meta)
        offsets.append(z[sl] - .75 * neural(model, features, meta))
    return x, torch.cat(metas), torch.cat(offsets)


def updated(base, support, inputs, rate):
    # BN running statistics and dropout stay fixed during small-label updates.
    model = copy.deepcopy(base).eval()
    model.requires_grad_(False)
    for part in (model.base.backbone.cnn_ppi[-1], model.base.head, model.residual):
        part.requires_grad_(True)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=rate, weight_decay=.01)
    y = torch.from_numpy(support["y"])
    count = np.bincount(support["y"], minlength=C) + .1
    adj = torch.tensor(np.log(count / count.sum() / prior), dtype=torch.float32)
    x, meta, offset = inputs
    gen = torch.Generator().manual_seed(97001)
    for _ in range(96):
        i = torch.randint(len(y), (128,), generator=gen)
        logits = offset[i] + .75 * neural(model, model.base.features(x[i]), meta[i])
        loss = F.cross_entropy(logits + adj, y[i])
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 5)
        opt.step()
    return model


@torch.no_grad()
def predict(model, inputs):
    x, meta, offset = inputs
    values = []
    for start in range(0, len(x), 256):
        sl = slice(start, start + 256)
        v = offset[sl] + .75 * neural(model, model.base.features(x[sl]), meta[sl])
        values.append(v.argmax(1))
    return torch.cat(values).numpy()


def support_set(recent, archive, pool):
    if not pool:
        return recent
    return {k: np.concatenate([recent[k], archive[k]]) for k in recent}


def development():
    seed = SEEDS[0]
    base = network(seed)
    q = load(202503, "test", seed)
    inputs = fixed_inputs(base, q)
    np.testing.assert_array_equal(predict(base, inputs), q["z"].argmax(1))
    archive = load(202412, "quota", seed)
    selection = {}
    for name in ("quota", "natural"):
        recent = load(202502, name, seed)
        runs = []
        for pool in (False, True):
            s = support_set(recent, archive, pool)
            train = fixed_inputs(base, s)
            for rate in (5e-5, 2e-4):
                model = updated(base, s, train, rate)
                pred = predict(model, inputs)
                runs.append({"pool": pool, "lr": rate, "f1": score(q["y"], pred, q["w"])["f1"]})
        selection[name] = {"runs": runs, "selected": max(runs, key=lambda d: d["f1"])}
    return selection


def evaluate(selection):
    results = {}
    for month in (202504, 202505):
        day = np.load(CACHE / f"{month}_fresh_days.npy")
        n = int(day.max() + 1)
        draws = np.random.default_rng(10853 + month).multinomial(n, np.full(n, 1/n), size=2000)
        scores = {k: [] for k in selection}
        draws_by_arm = {k: [] for k in selection}
        for seed in SEEDS:
            base = network(seed)
            q = load(month, "fresh", seed)
            query_inputs = fixed_inputs(base, q)
            archive = load(202412, "quota", seed)
            for name, dev in selection.items():
                recent = load(month - 1, name, seed)
                choice = dev["selected"]
                train = support_set(recent, archive, choice["pool"])
                fitted = updated(base, train, fixed_inputs(base, train), choice["lr"])
                ft = predict(fitted, query_inputs)
                adapter = fit_packet_update(recent, prior)
                common = adapter.predict(q["h"], q["z"], q["t"])
                pair = PairRepair(recent, archive, prior).predict(q["t"], common, .5).argmax(1)
                row, boot = {}, {}
                for arm, pred in (("finetune", ft), ("pair", pair)):
                    t = day_counts(q, pred, day)
                    row[arm] = score(q["y"], pred, q["w"])["f1"]
                    boot[arm] = (200 * (draws @ t[:, :, 0]) / np.maximum(1, draws @ t[:, :, 1])).mean(1)
                scores[name].append(row)
                draws_by_arm[name].append(boot["pair"] - boot["finetune"])
        results[month] = {}
        for name, rows in scores.items():
            delta = np.mean(draws_by_arm[name], axis=0)
            results[month][name] = {"seeds": rows,
                "pair_minus_finetune": float(np.mean([r["pair"] - r["finetune"] for r in rows])),
                "paired_day_interval": np.quantile(delta, [.025, .975]).tolist()}
        print(month, results[month], flush=True)
    return results


if __name__ == "__main__":
    setup(2)
    chosen = development()
    (HERE / "finetune_march.json").write_text(json.dumps(chosen, indent=2) + "\n")
    print("March choices", chosen, flush=True)
    output = evaluate(chosen)
    (HERE / "finetune_results.json").write_text(json.dumps(output, indent=2) + "\n")
