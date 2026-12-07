"""Eight-flow real-gradient, checkpoint reload, split and cache checks on CPU."""
import json
from pathlib import Path
import tempfile

import numpy as np
import torch

import pretrain_lab as lab
import teacher_lab


def main():
    torch.set_num_threads(2)
    root = Path(__file__).resolve().parents[2]
    lab.runner.legacy.CHECKPOINT = root / 'research/2026-09-22_plan_support/models/30pktTCNET_256_CESNET_QUIC22_Week46_Domains.pth'
    rng = np.random.default_rng(42)
    raw = np.zeros((8, 3, 30), dtype=np.int32)
    for i in range(8):
        count = 6 + i
        raw[i, 0, :count] = rng.integers(0, 2000, count)
        raw[i, 1, :count] = rng.choice([-1, 1], count)
        raw[i, 2, :count] = rng.integers(40, 1501, count)
    clean = torch.from_numpy(lab.runner.clip(raw))
    corrupted, mask = lab.mask_packets(clean, .5, torch.Generator().manual_seed(42))
    assert torch.equal(corrupted[:, 1], clean[:, 1])
    assert not corrupted[:, 0][mask].any() and not corrupted[:, 2][mask].any()
    assert mask.any(1).all() and ((clean[:, 1] != 0) & ~mask).any(1).all()
    for count in [2, 5, 7, 8]:
        chunks = lab.training_batches(count, 3, torch.Generator().manual_seed(42))
        assert all(len(chunk) >= 2 for chunk in chunks)
        assert torch.equal(torch.cat(chunks).sort().values, torch.arange(count))
    with tempfile.TemporaryDirectory(prefix='quic-pretrain-check-') as temporary:
        work = Path(temporary)
        (work / 'data').mkdir()
        ids = np.arange(8, dtype=np.uint32)
        dates = np.full(8, '20241201')
        labels = np.arange(8, dtype=np.int64) % 2
        for split, indices in [('train', np.arange(6)), ('validation', np.arange(6, 8))]:
            np.savez_compressed(work / f'domain_pretrain_{split}.npz', X=raw[indices], id=ids[indices],
                                date=dates[indices], y_domain=labels[indices], y=labels[indices])
        np.savez_compressed(work / 'data/pretrain_2024.npz', X=raw, id=ids + 100, date=dates, y_domain=labels)
        records = {}
        for objective in ['domain', 'masked']:
            for init in ['public', 'random']:
                name = f'{objective}_{init}'
                config = dict(name=name, objective=objective, init=init, seed=42, epochs=1,
                              batch=3, lr=.001, device='cpu', tap='pooled')
                record = lab.pretrain(work, config)
                assert record == lab.pretrain(work, config), 'Valid cache did not round-trip'
                assert record['initial_encoder_parameter_sha256'] != record['final_encoder_parameter_sha256']
                assert record['source']['shared_source_ids'] == 0 and not record['downstream_validation_used']
                state = torch.load(record['encoder_path'], weights_only=True, map_location='cpu')
                assert not any(key.startswith('classifier.') for key in state)
                assert any(int(value) > 0 for key, value in state.items() if key.endswith('num_batches_tracked'))
                model = teacher_lab.make_model(dict(config, encoder_path=record['encoder_path']), pretrained=False).eval()
                assert record['encoder_parameter_count'] == sum(parameter.numel() for key, parameter in model.backbone.named_parameters()
                                                                 if not key.startswith('classifier.'))
                with torch.inference_mode():
                    features = teacher_lab.extract_features(model, clean)
                assert features.shape == (8, 448) and torch.isfinite(features).all()
                records[name] = record
        for init in ['public', 'random']:
            assert records[f'domain_{init}']['initial_encoder_state_sha256'] == records[f'masked_{init}']['initial_encoder_state_sha256']
        assert records['domain_public']['initial_encoder_state_sha256'] != records['domain_random']['initial_encoder_state_sha256']
        try:
            lab.pretrain(work, dict(config, lr=.002))
        except AssertionError as error:
            assert 'cache config/data/source changed' in str(error)
        else:
            raise AssertionError('Mismatched cache accepted')
        print(json.dumps(dict(check='actual official encoder gradients and reload', combinations=4, flows=8,
                              encoder_dimension=448, classifier_free=True, cache_verified=True)))


if __name__ == '__main__':
    main()
