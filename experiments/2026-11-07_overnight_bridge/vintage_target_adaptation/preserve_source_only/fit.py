"""Keep one W44 update schedule and add an unlabeled preservation loss on past source flows."""
import copy
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

OUT = Path(__file__).resolve().parent
MID = OUT.parent / 'middle_followup'
sys.path.insert(0, str(MID))
from train_middle import BLOCK, D, HEAD, SEEDS, WEIGHT_DECAY, batches, name_hash, st, w44
from vintage_utils import keys, mix64
from setup_kd import atomic_npz

SALT = 202611071001
PRESENTATIONS = 13560
TEMPERATURE = 2.
PREFIXES = (HEAD, BLOCK)


def replay_inputs(seed, w44_x):
    study = D / 'student_support'
    raw = st.rc.read(study / f'seed_{seed}.json')['n']
    cache = study / f'soft_{seed}.npz'
    assert st.rc.sha(cache) == raw['soft_sha']
    assert raw['streams']['original'] == raw['streams']['expanded']
    with np.load(cache) as z:
        seen_ids = z['id']
    fit = D / f'teacher/extended/fit_{seed}.npz'
    meta = st.rc.read(fit.parent / 'pool_lock.json')['fits'][str(seed)]
    assert st.rc.sha(fit) == meta['sha256']
    with np.load(fit) as z:
        qids = z['id']
    assert np.unique(qids).size == len(qids)
    old = meta['old_n']
    files = [(label, path, 0) for label, path in list(st.blocks(seed))[1:]]
    files.append(('Q1_extra', fit, old))
    full_ids = [qids]
    for _, path, _ in files[:-1]:
        with np.load(path) as z:
            full_ids.append(z['id'])
    uniq, counts = np.unique(np.concatenate(full_ids), return_counts=True)
    duplicated = uniq[counts > 1]
    chunks, input_ids, block_names = [], [], []
    receipts = {}
    for label, path, offset in files:
        with np.load(path) as z:
            ids = z['id'][offset:]
            select = np.isin(ids, seen_ids) & ~np.isin(ids, duplicated)
            chunks.append(z['X'][offset:][select])
            input_ids.append(ids[select])
            block_names.append(np.full(int(select.sum()), label))
        receipts[label] = dict(file=str(path.relative_to(D.parents[1])), sha=st.rc.sha(path),
                               eligible=int(select.sum()))
    x = np.concatenate(chunks)
    ids = np.concatenate(input_ids)
    names = np.concatenate(block_names)
    assert np.unique(ids).size == len(ids) and len(ids) >= PRESENTATIONS
    ppi = keys(x)
    unique, multiplicity = np.unique(ppi, return_counts=True)
    collision = np.isin(ppi, unique[multiplicity > 1])
    overlap = np.isin(ppi, keys(w44_x))
    allowed = np.flatnonzero(~(collision | overlap))
    selected = allowed[np.argsort(mix64(ids[allowed], SALT), kind='stable')[:PRESENTATIONS]]
    assert len(selected) == PRESENTATIONS
    f = OUT / f'replay_inputs_s{seed}.npz'
    atomic_npz(f, id=ids[selected], X=x[selected], training_block=names[selected])
    return torch.as_tensor(x[selected].astype('f4')), dict(
        receipts=receipts, cache_sha=raw['soft_sha'], cache_unique=len(seen_ids),
        all_unique_ids_in_domain=len(ids), ambiguous_original_Q1_excluded=old,
        duplicate_ids_in_raw_source=len(duplicated), duplicate_ppi_rows=int(collision.sum()),
        w44_matching_ppi_rows=int(overlap.sum()),
        selected=dict(zip(*[a.tolist() for a in np.unique(names[selected],return_counts=True)],strict=True)),
        ids_sha=name_hash(ids[selected]), ppi_sha=name_hash(x[selected]), file_sha=st.rc.sha(f))


def train(seed, base, x, y, raw, target_order):
    model = copy.deepcopy(base).eval().requires_grad_(False)
    groups = []
    rates = (.001, .00012)
    for prefix, lr in zip(PREFIXES, rates, strict=True):
        params = [p.requires_grad_(True) for name,p in model.named_parameters() if name.startswith(prefix)]
        assert params
        groups.append(dict(params=params, lr=lr))
    optimizer = torch.optim.AdamW(groups, weight_decay=WEIGHT_DECAY)
    trainable = [p for p in model.parameters() if p.requires_grad]
    assert sum(p.numel() for p in trainable) == 209684
    freq = torch.bincount(y, minlength=20)
    weights = (freq[y].float()+1).rsqrt()
    weights /= weights.mean()
    source_at = 0
    losses = []
    # Both copies remain in eval mode, so source targets, BN buffers and target dropout are fixed.
    for step, ix in enumerate(target_order):
        for group, start in zip(optimizer.param_groups, rates, strict=True):
            group['lr'] = start*(.1+.45*(1+math.cos(math.pi*step/(len(target_order)-1))))
        target_ce = (F.cross_entropy(model(x[ix]), y[ix], reduction='none') * weights[ix]).mean()
        xx = raw[source_at:source_at+len(ix)]
        with torch.no_grad():
            original = (base(xx) / TEMPERATURE).softmax(1)
        learner = (model(xx) / TEMPERATURE).log_softmax(1)
        keep = F.kl_div(learner, original, reduction='batchmean') * TEMPERATURE**2
        loss = target_ce + keep
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.)
        optimizer.step()
        source_at += len(ix)
        losses.append((float(target_ce.detach()), float(keep.detach())))
    assert source_at == len(raw) == PRESENTATIONS
    return model, np.asarray(losses)


def checked_states(seed, base, model, old_b):
    records = {}
    for arm, net in [('midpoint', copy.deepcopy(base).eval()), ('replay', model)]:
        old = base.state_dict()
        weights = net.state_dict()
        changed = []
        for key, init in old.items():
            if key.startswith(PREFIXES) and key in dict(base.named_parameters()):
                if arm == 'midpoint':
                    weights[key].copy_(torch.lerp(init, old_b[key], .5))
                changed.append(dict(name=key,n=init.numel(),changed=int((weights[key]!=init).sum()),
                                    l2_delta=float((weights[key].double()-init.double()).norm())))
            else:
                assert torch.equal(init, weights[key]) and torch.equal(init,old_b[key]), key
        assert sum(r['n'] for r in changed)==209684
        f = OUT / f'{arm}_s{seed}.pt'
        temp = f.with_suffix('.tmp')
        torch.save(weights, temp)
        temp.replace(f)
        records[arm] = dict(file=f.name,sha=st.rc.sha(f),params=sum(p.numel() for p in net.parameters()),updated=changed)
    return records


def main():
    st.setup()
    assert not (OUT/'models_lock.json').exists()
    old = st.rc.read(MID/'models_lock.json')
    x, ids, y, inscope = w44()
    inp = torch.from_numpy(x[inscope]); yy=torch.from_numpy(y[inscope].astype('i8'))
    all_records = {}; artifacts = {}
    for seed in SEEDS:
        base = st.load(seed,'expanded_KD').eval().requires_grad_(False)
        assert st.weights_hash(base) == old['sources'][str(seed)]['base_state_hash']
        order = batches(seed)
        assert name_hash(np.concatenate(order)) == old['sources'][str(seed)]['order']
        source_row = next(r for r in old['trained'] if r['arm']=='block_ce' and r['seed']==seed)
        bf = MID / f'block_ce_s{seed}.pt'
        assert st.rc.sha(bf)==source_row['sha']
        raw, raw_receipt = replay_inputs(seed, x)
        model, losses = train(seed,base,inp,yy,raw,order)
        all_records[seed] = dict(source=raw_receipt,baseline_B_sha=source_row['sha'],parent_state_sha=st.weights_hash(base),
           target_order_sha=name_hash(np.concatenate(order)),loss_means=losses.mean(0).tolist(),
           target_optimizer_steps=len(order),target_presentations=len(raw),source_presentations=len(raw),
           fits=checked_states(seed, base, model, torch.load(bf,weights_only=True,map_location='cpu')))
        for k,r in all_records[seed]['fits'].items():
            artifacts[r['file']]=r['sha']
        print(seed, 'complete', raw_receipt['selected'], flush=True)
    st.rc.dump(OUT/'models_lock.json',dict(utc=datetime.now(timezone.utc).isoformat(),prior_lock=st.rc.sha(MID/'models_lock.json'),
        plan=st.rc.sha(OUT/'PLAN.md'),code=st.rc.sha(Path(__file__)),seeds=all_records,artifacts=artifacts,
        eval_inputs_used_in_training=[],new_target_labels=0,new_source_labels=0,budget=1024,in_scope=678))
    print('SEALED',st.rc.sha(OUT/'models_lock.json'),flush=True)


if __name__=='__main__':
    main()
