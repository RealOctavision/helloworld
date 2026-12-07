"""Focused CPU contract check; synthetic data proves wiring, not model quality."""
import argparse
import copy
import csv
import json
from pathlib import Path
import tempfile

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import teacher_lab as lab


def raw_data(count, seed):
    rng = np.random.default_rng(seed)
    x = np.zeros((count, 3, 30), dtype=np.float32)
    x[:, 0] = rng.integers(0, 200, (count, 30))
    x[:, 0, 0] = 0
    x[:, 1] = rng.choice([-1, 1], (count, 30))
    x[:, 2] = rng.integers(40, 1501, (count, 30))
    return x


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, default=lab.HERE.parents[1] /
                        'research/2026-09-22_plan_support/models/30pktTCNET_256_CESNET_QUIC22_Week46_Domains.pth')
    args = parser.parse_args()
    torch.set_num_threads(1)
    lab.legacy.CHECKPOINT = args.checkpoint.resolve()
    lab.legacy.CLASSES = ['a', 'b']
    assert lab.legacy.digest(args.checkpoint) == lab.PUBLIC_SHA256
    base = dict(name='check', model='M2', seed=7, budget=2, tap='pooled',
                bn_freeze=True, max_epochs=2, patience=0, batch=3, device='cpu')
    model = lab.make_model(base, pretrained=True)
    scratch = lab.make_model(dict(base, model='M1'), pretrained=True)
    torch.testing.assert_close(model.backbone.classifier.weight, scratch.backbone.classifier.weight)
    torch.testing.assert_close(model.backbone.classifier.bias, scratch.backbone.classifier.bias)
    assert isinstance(model.backbone.mlp_shared, nn.Identity)
    x = torch.from_numpy(lab.runner.clip(raw_data(4, 1)))
    model.eval()
    pooled = []
    hook = model.backbone.cnn_ppi_global_pool.register_forward_hook(lambda _m, _i, output: pooled.append(output))
    features = lab.extract_features(model, x)
    hook.remove()
    assert features.shape == (4, 448) and features.requires_grad
    torch.testing.assert_close(features, pooled[0])
    refined = lab.make_model(dict(base, tap='refined'), pretrained=True)
    assert not isinstance(refined.backbone.mlp_shared, nn.Identity)
    assert lab.extract_features(refined, x).shape == (4, 448)
    norms = [module for module in model.modules() if isinstance(module, nn.modules.batchnorm._BatchNorm)]
    before = [(module.running_mean.clone(), module.running_var.clone(), module.num_batches_tracked.clone()) for module in norms]
    model.train()
    assert all(not module.training and module.weight.requires_grad for module in norms)
    objective = F.cross_entropy(model(x), torch.tensor([0, 1, 0, 1]))
    assert torch.isfinite(objective)
    optimizer = lab.optimizer_for(model, lab.settings(base))
    optimizer.zero_grad()
    objective.backward()
    assert all(module.weight.grad is not None for module in norms)
    optimizer.step()
    for module, buffers in zip(norms, before):
        for actual, expected in zip([module.running_mean, module.running_var, module.num_batches_tracked], buffers):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    reference = copy.deepcopy(model).eval().requires_grad_(False)
    states = [module.training for module in model.modules()]
    penalty = lab._feature_penalty(model, reference, x)
    assert float(penalty.detach()) == 0. and penalty.requires_grad
    assert states == [module.training for module in model.modules()]
    affine_frozen = lab.make_model(dict(base, bn_affine_freeze=True))
    assert all(not module.weight.requires_grad for module in affine_frozen.modules()
               if isinstance(module, nn.modules.batchnorm._BatchNorm))
    last = lab.make_model(dict(base, freeze='last'))
    assert not last.backbone.cnn_ppi[0].conv1.weight.requires_grad
    assert last.backbone.cnn_ppi[-1].conv1.weight.requires_grad
    head = lab.make_model(dict(base, freeze='head'))
    assert all(name.startswith('backbone.classifier.') for name, p in head.named_parameters() if p.requires_grad)
    assert lab.cosine_multiplier(0, 8, 2) == 1 / 3
    assert lab.cosine_multiplier(2, 8, 2) == 1.
    assert lab.cosine_multiplier(8, 8, 2) == 0.
    assert lab.cosine_multiplier(0, 8, 0) == 1.
    layered = lab.optimizer_for(model, lab.settings(dict(base, lr_mult=.5)))
    expected_lrs = {.0001 * .5 ** depth for depth in range(6)}
    assert {group['lr'] for group in layered.param_groups} == expected_lrs
    assert len([p for group in layered.param_groups for p in group['params']]) == len([p for p in model.parameters() if p.requires_grad])
    with tempfile.TemporaryDirectory() as directory:
        work = Path(directory)
        encoder = work / 'encoder.pt'
        torch.save({k: v for k, v in model.backbone.state_dict().items() if not k.startswith('classifier.')}, encoder)
        loaded = lab.make_model(dict(base, encoder_path='encoder.pt', work=str(work)))
        for name, value in model.backbone.state_dict().items():
            if not name.startswith('classifier.'):
                torch.testing.assert_close(loaded.backbone.state_dict()[name], value)
        torch.testing.assert_close(loaded.backbone.classifier.weight, scratch.backbone.classifier.weight)
        for name, seed in [('train_seed7.npz', 1), ('validation.npz', 2)]:
            np.savez_compressed(work / name, X=raw_data(4, seed), y=np.array([0, 1, 0, 1], dtype=np.int64),
                                id=np.arange(4) + seed * 10, date=np.full(4, '20250101' if seed == 1 else '20250201'))
        config = dict(base, schedule='cosine', l2sp=.01, ldifs=.1)
        record = lab.train_one(work, config)
        assert record['status'] == 'complete' and record['epochs_run'] == 2
        out = lab.runner.output_dir(work, config)
        reloaded = lab.make_model(config)
        reloaded.load_state_dict(torch.load(out / 'best.pt', weights_only=True), strict=True)
        assert torch.isfinite(lab.runner.logits(reloaded, x)).all()
        assert record == lab.train_one(work, config)
        rows = list(csv.DictReader((out / 'history.csv').open()))
        assert len(rows) == 2 and all(np.isfinite(float(row['train_objective'])) for row in rows)
        try:
            lab.train_one(work, dict(config, lr=.001))
        except ValueError:
            pass
        else:
            raise AssertionError('Changed config reused a completed run')
    print(json.dumps(dict(status='passed', public_sha256=lab.PUBLIC_SHA256,
                          checks=['strict pretrained load', 'paired M1/M2 heads', 'pooled tap',
                                  'BN buffers/gradients', 'affine and stage freezing', 'cosine boundaries',
                                  'layerwise LR coverage', 'encoder-only reload', 'finite training/reload',
                                  'resume config/code/data/checkpoint identity'])))


if __name__ == '__main__':
    main()
