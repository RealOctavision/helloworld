"""Check actual completed stage selection against saved runs, without retraining."""
import argparse
import json
from pathlib import Path
import statistics

import runner


def check_teacher(work):
    summary = json.loads((work / 'teacher_summary.json').read_text())
    assert summary['status'] == 'stage_complete' and summary['selection'] == 'February only'
    means = []
    for candidate in summary['confirmed']:
        values = []
        for seed in [42, 43, 44]:
            out = runner.output_dir(work, dict(candidate['config'], seed=seed))
            metrics = json.loads((out / 'metrics.json').read_text())
            assert metrics['status'] == 'complete'
            assert runner.legacy.digest(out / 'best.pt') == metrics['checkpoint_sha256']
            values.append(metrics['val']['macro_f1'])
        assert values == candidate['seeds']
        assert statistics.mean(values) == candidate['mean']
        assert statistics.stdev(values) == candidate['sd']
        means.append(candidate['mean'])
    assert summary['selected']['mean'] == max(means)
    print('TEACHER_SELECTION_AND_CHECKPOINTS_VERIFIED', len(means), flush=True)


def check_transfer(work):
    summary = json.loads((work / 'transfer_summary.json').read_text())
    assert summary['status'] == 'stage_complete'
    assert {(r['pretraining']['objective'], r['pretraining']['init'], r['config']['budget'])
            for r in summary['rows']} == {(o, i, n) for o in ['domain', 'masked']
                                          for i in ['public', 'random'] for n in [200, 1000]}
    assert {r['config']['budget'] for r in summary['matched_controls']} == {200, 1000}
    for config in summary['confirmed']:
        for seed in [42, 43, 44]:
            out = runner.output_dir(work, dict(config, seed=seed))
            metrics = json.loads((out / 'metrics.json').read_text())
            assert metrics['status'] == 'complete'
            assert runner.legacy.digest(out / 'best.pt') == metrics['checkpoint_sha256']
    print('TRANSFER_COMPARISONS_AND_CHECKPOINTS_VERIFIED', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--stage', choices=['teacher', 'transfer'], required=True)
    args = parser.parse_args()
    (check_teacher if args.stage == 'teacher' else check_transfer)(args.work)
