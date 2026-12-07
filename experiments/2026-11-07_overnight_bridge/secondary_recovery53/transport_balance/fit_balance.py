"""Single follow-up: change only the loss measure in the archived matched 800 updates."""
import csv
from datetime import datetime, timezone
import hashlib
import importlib.util
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
PREV = HERE.parent
sys.path.insert(0, str(PREV))
import model as base
p = base.p


def previous_fit():
    spec = importlib.util.spec_from_file_location("unweighted_800_recovery", PREV / "fit.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


old = previous_fit()
ARMS = {"rank_weighted": "rank_kd", "full_weighted": "full_kd"}


def load_weighted(seed, arm):
    assert seed in (501, 502) and arm in ARMS
    receipt = p.core.read(HERE / f"seed_{seed}.json")["arms"][arm]
    weights = HERE / f"{arm}_{seed}.pt"
    assert p.core.sha(weights) == receipt["checkpoint_sha"]
    net = base.Standalone(seed, low_rank=arm == "rank_weighted")
    net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    assert base.tensors_sha(net.state_dict()) == receipt["final"]
    return net.eval()


def exposure(seed, idx, y, history_size, previous):
    source = p.original.OLD / "data_m/expanded_manifest.json"
    frozen = p.HERE / "decision/selection.json"
    raw, selection = p.core.read(source), p.core.read(frozen)
    assert raw["train_months"] == p.core.TRAIN_MONTHS
    assert p.core.sha(source) == selection["bindings"][str(source.relative_to(p.ROOT))]
    populations = np.array([raw["source_train_population_counts"][str(m)] for m in raw["train_months"]], dtype="f8")
    prior_by_month = (populations + 1) / (populations + 1).sum(1, keepdims=True)
    prior = prior_by_month.mean(0)
    assert np.array_equal(np.log(prior), np.array(selection["prior"]))
    label = y.numpy()
    hist_rows = idx[idx < history_size]
    recent_rows = idx[idx >= history_size]
    count = lambda rows: np.bincount(label[rows], minlength=53)
    hist_count, recent_count = count(hist_rows), count(recent_rows)
    drawn = hist_count + recent_count
    assert drawn.tolist() == previous["drawn_by_class"]
    observed = drawn / idx.size
    target = (1 / 53 + prior) / 2
    mult = target / observed
    expected = drawn * mult / idx.size
    np.testing.assert_allclose(expected, target, rtol=1e-14)
    assert abs(expected.sum() - 1) < 1e-12
    fields = ["service","history_draws","march_draws","total_draws","draw_share","seven_month_smoothed_prior","target_halfnatural_halfuniform","loss_multiplier","effective_loss_share"]
    output = HERE / f"class_exposure_{seed}.csv"
    with output.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(fields)
        for c, name in enumerate(p.core.CLASSES):
            writer.writerow([name,hist_count[c],recent_count[c],drawn[c],observed[c],prior[c],target[c],mult[c],expected[c]])
    audit = dict(table_sha=p.core.sha(output), formula="target=(1/53 + mean seven TRAIN month Laplace priors)/2; w=target/observed",
                 mean_weight=expected.sum(), min_weight=mult.min(),max_weight=mult.max(),
                 row_effective_sample_size=float(idx.size / np.sum(observed * mult ** 2)),
                 f32_class_weights_sha=p.digest_array(mult.astype("f4")), draws_sha=p.digest_array(idx),
                 draws=idx.size, unique_rows=len(np.unique(idx)), history=len(hist_rows), distinct_history=len(np.unique(hist_rows)),
                 march=len(recent_rows), distinct_march=len(np.unique(recent_rows)), months=raw["train_months"],
                 prior_source=str(source.relative_to(p.ROOT)), prior_source_sha=p.core.sha(source),
                 frozen_logprior_sha=p.core.sha(frozen), prior_from_raw_counts_verified=True,
                 old_sampler_reproduced=True,maximum_absolute_target_share_error=float(abs(expected-target).max()))
    old.store(HERE/f"sampler_{seed}.json", audit)
    return torch.tensor(mult, dtype=torch.float32), audit


def fit_arm(seed, arm, data, y, q, idx, weights, previous):
    matching = previous["arms"][ARMS[arm]]
    net = base.Standalone(seed, low_rank=arm == "rank_weighted")
    initial = base.tensors_sha(net.state_dict())
    bn = old.frozen_buffers(net)
    assert initial == matching["initial"] and bn == matching["bn_initial_final"]
    net.fit_mode()
    opt = torch.optim.AdamW(net.parameters(), lr=.00006, weight_decay=.00015)
    generator = torch.Generator().manual_seed(seed + 746212)
    torch.manual_seed(seed + 728013)
    start = time.monotonic()
    augmented, rng = hashlib.sha256(), hashlib.sha256()
    trace = []
    for i, rows in enumerate(idx):
        xb = data[rows].clone()
        if i % 2 == 0:
            noise = torch.randint(-8, 9, (len(rows),30), generator=generator)
            xb[:,2] = torch.where(xb[:,1] != 0,(xb[:,2] + noise).clamp(1,1500),0)
        augmented.update(xb.numpy().tobytes())
        rng.update(torch.get_rng_state().numpy().tobytes())
        lr = .000015 + (.00006-.000015)*.5*(1+math.cos(math.pi*i/(old.STEPS-1)))
        opt.param_groups[0]["lr"] = lr
        pred = net(xb)
        labels, soft = y[rows], q[rows]
        logp_t = (pred/2).log_softmax(1)
        ce = F.cross_entropy(pred, labels, label_smoothing=.015, reduction="none")
        kl = F.kl_div(logp_t, soft, reduction="none").sum(1)
        per_row = .65*ce + .35*4*kl
        if i in (0,799):
            before_weight = .65*F.cross_entropy(pred, labels, label_smoothing=.015)+.35*4*F.kl_div(logp_t,soft,reduction="batchmean")
            torch.testing.assert_close(per_row.mean(),before_weight,atol=5e-7,rtol=1e-6)
            if i == 0:
                assert abs(before_weight.item()-matching["steps"][0]["loss"]) < 5e-7
                per_row_grad = torch.autograd.grad(per_row.mean(),pred,retain_graph=True)[0]
                old_grad = torch.autograd.grad(before_weight,pred,retain_graph=True)[0]
                torch.testing.assert_close(per_row_grad,old_grad,atol=1e-8,rtol=1e-5)
        loss = (weights[labels]*per_row).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if i == 0:
            assert all(w.grad is not None and torch.isfinite(w.grad).all() for w in net.parameters())
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(),3,error_if_nonfinite=True)
        opt.step()
        if i in (0,199,399,599,799):
            trace.append(dict(step=i+1,lr=lr,loss=loss.item(),unweighted_same_logits=per_row.mean().item(),grad_norm=float(norm)))
            print(seed,arm,i+1,round(time.monotonic()-start,2),flush=True)
    assert augmented.hexdigest() == matching["augmented_input_sha"]
    assert rng.hexdigest() == matching["dropout_sha"]
    assert old.frozen_buffers(net) == bn
    net.eval()
    cp = HERE / f"{arm}_{seed}.pt"
    torch.save(net.state_dict(), cp)
    final = base.tensors_sha(net.state_dict())
    assert final != matching["final"] and final != initial
    return dict(matched=ARMS[arm], matched_checkpoint_sha=matching["checkpoint_sha"], initial=initial,
                final=final, checkpoint_sha=p.core.sha(cp), augmented_input_sha=augmented.hexdigest(),dropout_sha=rng.hexdigest(),
                steps=trace, bn_initial_final=bn, active_params=base.count(net), seconds=time.monotonic()-start,
                matched_initial_and_aug_and_dropout_and_bn=True, unit_weight_original_loss_gradient_verified=True)


def train(seed):
    assert seed in (501,502) and not (HERE/f"seed_{seed}.json").exists()
    start_utc = datetime.now(timezone.utc).isoformat()
    p.core.setup(1)
    previous = p.core.read(PREV/f"seed_{seed}.json")
    for name in ("model.py","fit.py","PLAN.md"):
        assert previous["files"][name] == p.core.sha(PREV/name)
    x,y,hist,march = p.original.dataset()
    assert p.digest_array(x) == previous["order_input"] and p.digest_array(y.numpy()) == previous["order_label"]
    assert p.digest_array(hist) == previous["historical_index"] and len(y) == previous["rows"]
    metadata = p.core.read(p.HERE/f"targets_{seed}.json")
    target_file = p.HERE/f"targets_{seed}.npz"
    assert p.core.sha(target_file) == previous["teacher_target_file"] == metadata["sha256"]
    assert metadata["order_input_hash"] == previous["order_input"]
    with np.load(target_file) as z:
        q = torch.from_numpy(z["fusion"])
    assert p.digest_array(q.numpy()) == previous["teacher_target_values"]
    data = torch.as_tensor(np.ascontiguousarray(x,dtype="f4"))
    idx = old.batches(seed,len(hist),march["y"])
    assert p.digest_array(idx) == previous["draws"]
    weights,sampler = exposure(seed,idx,y,len(hist),previous)
    result = dict(seed=seed,start_utc=start_utc,inputs_order=previous["order_input"],
                  labels_order=previous["order_label"],teacher_targets_array=previous["teacher_target_values"],
                  teacher_targets_file=previous["teacher_target_file"],previous_receipt=p.core.sha(PREV/f"seed_{seed}.json"),
                  files={n:p.core.sha(HERE/n) for n in ("PLAN.md","fit_balance.py")},sampler=sampler,
                  rows=len(y),update_count=old.STEPS,presentations=idx.size,arms={})
    for arm in ARMS:
        result["arms"][arm]=fit_arm(seed,arm,data,y,q,idx,weights,previous)
    result["end_utc"]=datetime.now(timezone.utc).isoformat()
    old.store(HERE/f"seed_{seed}.json",result)


if __name__ == "__main__":
    train(int(sys.argv[1]))
