"""Small real-input smoke for complete pipeline, caching, and epoch resumption."""
import argparse
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace

import numpy as np
import torch

import run_experiment as run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--real-data', type=Path, default=run.HERE.parent / '2026-10-01_autoloop/temporal_sampling/train_seed42.npz')
    parser.add_argument('--public-checkpoint', type=Path, default=run.HERE.parents[1] / 'research/2026-09-22_plan_support/models/30pktTCNET_256_CESNET_QUIC22_Week46_Domains.pth')
    args = parser.parse_args()
    with np.load(args.real_data, allow_pickle=False) as source:
        x = source['X'][:32].copy()
    with tempfile.TemporaryDirectory(prefix='large_teacher_check_') as directory:
        root = Path(directory)
        (root / 'data').mkdir()
        def split(name, start, stop, month, classes):
            indexes = np.arange(start, stop)
            np.savez_compressed(root / 'data' / name, X=x[indexes], y=indexes % classes,
                                id=indexes, date=np.full(len(indexes), month + '01'))
        split('domain_pretrain_train.npz', 0, 8, '202501', 4)
        split('domain_pretrain_validation.npz', 8, 16, '202501', 4)
        split('train_seed42.npz', 16, 24, '202501', 20)
        split('validation.npz', 24, 32, '202502', 20)
        manifest = dict(classes=[f'app_{i}' for i in range(20)], domain_classes=[f'domain_{i}' for i in range(4)],
                        note='Smoke fixture: real PPI with synthetic labels/dates. Not model-quality evidence.')
        run.atomic_json(root / 'data/data_manifest.json', manifest)
        options = SimpleNamespace(root=root, device='cpu', threads=2, seed=42, batch=8,
                                  pretrain_epochs=1, finetune_epochs=1, student_epochs=1,
                                  public_checkpoint=args.public_checkpoint, teachers_only=False)
        result = run.run(options)
        assert result['status'] == 'complete' and result['student_initialization_matched']
        assert len(result['pretraining']) == 2 and len(result['teachers']) == 3 and len(result['students']) == 3
        assert all(value['parameters'] == 302612 for value in result['students'].values())
        # Reuse all complete stages and training-only target caches.
        cached = run.run(options)
        assert cached == result

        train = run.read_split(root / 'data/train_seed42.npz', 20)
        val = run.read_split(root / 'data/validation.npz', 20)
        config = dict(name='resume_check', epochs=2, seed=42, batch=4, lr=.001,
                      weight_decay=.0001, patience=0, selection='macro_f1', alpha=.5, tau=2.)
        identity = dict(fixture='same ordered real inputs, synthetic labels')
        device = torch.device('cpu')
        full, expected = run.stage_train(root / 'uninterrupted', run.build_student(20, 42),
            train, val, manifest['classes'], config, identity, device)
        original_log = run.log
        def interrupt_after_epoch(event, **values):
            if event == 'epoch' and values.get('epoch') == 1:
                raise KeyboardInterrupt('Simulate disconnect after saved epoch')
        run.log = interrupt_after_epoch
        try:
            run.stage_train(root / 'resumed', run.build_student(20, 42), train, val,
                            manifest['classes'], config, identity, device)
        except KeyboardInterrupt:
            pass
        else:
            raise AssertionError('Interruption was not exercised')
        finally:
            run.log = original_log
        resumed, actual = run.stage_train(root / 'resumed', run.build_student(20, 42),
            train, val, manifest['classes'], config, identity, device)
        assert full['optimizer_steps'] == resumed['optimizer_steps'] == 4
        assert full['validation'] == resumed['validation']
        assert all(torch.equal(value, actual.state_dict()[key]) for key, value in expected.state_dict().items())
        try:
            run.stage_train(root / 'resumed', run.build_student(20, 42), train, val,
                            manifest['classes'], dict(config, lr=.002), identity, device)
        except ValueError:
            pass
        else:
            raise AssertionError('Cache accepted changed configuration')
        print(json.dumps(dict(check='complete real-input fixture pipeline, all-stage cache reuse, exact interrupted resume, changed-config rejection',
                              source=str(args.real_data), quality_evaluated=False, passed=True)))


if __name__ == '__main__':
    main()
