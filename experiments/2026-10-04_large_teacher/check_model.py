"""Focused architecture, finite-gradient, transfer-head, and strict-reload check."""
import argparse
import io
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from cesnet_models.models import model_30pktTCNET_256

from model import StableGeM, build_teacher, prepare_inputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    default = Path(__file__).resolve().parents[1] / '2026-10-01_autoloop/temporal_sampling/train_seed42.npz'
    parser.add_argument('--data', type=Path, default=default)
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.data.exists():
        if args.data.suffix == '.npz':
            with np.load(args.data, allow_pickle=False) as data:
                raw = data['X'][:8].copy()
        else:
            raw = np.load(args.data, allow_pickle=False)[:8].copy()
        source = str(args.data)
    else:
        raw = np.zeros((8, 3, 30), dtype=np.float32)
        raw[:, 0, 1:12] = 10
        raw[:, 1, :12] = [1, -1] * 6
        raw[:, 2, :12] = np.arange(12) * 100 + 30
        source = 'synthetic valid PPI; requested data path unavailable'
    x = torch.from_numpy(prepare_inputs(raw))
    assert len(x) >= 2

    # The base has exactly the legacy backbone parameter shapes/refined tap.
    legacy = model_30pktTCNET_256().backbone_model
    legacy.classifier = nn.Linear(448, 20)
    base = build_teacher('base', 20)
    legacy_shapes = {k: tuple(v.shape) for k, v in legacy.state_dict().items()}
    base_shapes = {k: tuple(v.shape) for k, v in base.backbone.state_dict().items()}
    assert legacy_shapes == base_shapes
    assert sum(p.numel() for p in base.parameters()) == 897641

    # This specifically covers the zero-activation/high-p failure from prior runs.
    for exponent in [3., 6.7403178215026855, 8., 20.]:
        pool = StableGeM(1, p=exponent, learnable_p=True)
        values = torch.zeros(2, 3, 5, requires_grad=True)
        pool(values).sum().backward()
        assert torch.isfinite(values.grad).all() and torch.isfinite(pool.p.grad).all()

    rows = []
    for size in ['base', 'wide']:
        model = build_teacher(size, 20, seed=42)
        same = build_teacher(size, 20, seed=42)
        assert all(torch.equal(value, same.state_dict()[key]) for key, value in model.state_dict().items())
        parameters = sum(p.numel() for p in model.parameters())
        if size == 'wide':
            assert 3_000_000 <= parameters <= 4_000_000
        model.train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
        logits = model(x)
        assert logits.shape == (len(x), 20) and torch.isfinite(logits).all()
        loss = torch.nn.functional.cross_entropy(logits, torch.arange(len(x)) % 20)
        loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
        optimizer.step()
        assert all(torch.isfinite(p).all() for p in model.parameters())
        model.eval()
        with torch.no_grad():
            expected = model(x)
        saved = io.BytesIO()
        torch.save(model.state_dict(), saved)
        saved.seek(0)
        reload = build_teacher(size, 20, seed=0).eval()
        reload.load_state_dict(torch.load(saved, weights_only=True, map_location='cpu'), strict=True)
        with torch.no_grad():
            torch.testing.assert_close(expected, reload(x), rtol=0, atol=0)
        encoder = {k: v.clone() for k, v in model.backbone.state_dict().items() if not k.startswith('classifier.')}
        model.reset_classifier(37, seed=42)
        assert all(torch.equal(v, model.backbone.state_dict()[k]) for k, v in encoder.items())
        with torch.no_grad():
            assert model(x).shape == (len(x), 37)
        rows.append(dict(size=size, parameters_20class=parameters, features=model.num_features,
                         loss=float(loss.detach()), finite_forward_backward=True, exact_reload=True,
                         reset_preserves_encoder=True))
    print(json.dumps(dict(input_source=source, rows=len(x), base_matches_legacy_shapes=True,
                          stable_gem_high_p_check=True, models=rows), indent=2))


if __name__ == '__main__':
    main()
