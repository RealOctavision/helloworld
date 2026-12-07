"""Fixed linear rejection heads on the two improved seed42 one-second models."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import roc_auc_score
import runner
import teacher_lab
import generalization_lab as g
import student_width4
from run_frozen_rejector import read_npz, fit_detector, probability
from run_joint_rejection import joint_score
from run_one_second_input import crop
from run_monthly_open_set import input_keys, summarize
from analyze_matched_coverage import matched_retention, TARGETS

READ = lambda p: json.loads(Path(p).read_text())
LABELS = ['Deadline_teacher_1000ms', 'Deadline_student_KD_new']


@torch.inference_mode()
def cpu_features(model, raw, config):
    # The previous CUDA extractor is immutable experiment evidence; reuse its model taps on CPU.
    teacher = config['model'] in ['M1', 'M2', 'FrozenLinear']
    assert config.get('drop') is None
    embeddings, logits = [], []
    for start in range(0, len(raw), 8):
        x = torch.from_numpy(runner.clip(g.perturb(raw[start:start+8], 'baseline', np.random.default_rng(0))))
        f = teacher_lab.extract_features(model, x) if teacher else model.forward_features(x)
        score = model.backbone.forward_head(f) if teacher else model.head(f)
        assert torch.isfinite(f).all() and torch.isfinite(score).all()
        embeddings.append(f.numpy()); logits.append(score)
    return np.concatenate(embeddings), torch.cat(logits)


def setup(root):
    history = READ(root / 'historical_open_set/plan.json')
    selected = [next(c for c in history['candidates'] if c['name'] == label) for label in LABELS]
    references = READ(root / 'current_runtime_results/matched_coverage/plan.json')['records']
    references = [r for r in references if r['label'] in LABELS]
    assert len(references) == 8
    return selected, references


def load_candidate(root, candidate):
    run = root / 'current_runtime_results' / Path(candidate['run_dir']).relative_to('/content/quic_autoloop_20261001')
    model, config, record = g.load_run(run.parents[2], run, 'cpu')
    assert record['checkpoint_sha256'] == candidate['checkpoint_sha256']
    return model.requires_grad_(False), config, run


def main(root):
    report = root / 'deadline_frozen_rejector'; report.mkdir(exist_ok=True)
    selected, references = setup(root)
    train_path = root / 'rejector_data/january_rejector_train.npz'; val_path = root / 'data/validation.npz'
    assert runner.legacy.digest(train_path) == '34afcb804469b51fff4a37eb0ccc7db31cea218873b6ad4eb3223e89aca74e37'
    assert runner.legacy.digest(val_path) == '4b271a7d9f62b0439094f1a1fd889bf37d0aef93a735054fd7a24b31f1c2e844'
    plan = dict(candidates=selected, references=references, train_sha256=runner.legacy.digest(train_path),
        validation_sha256=runner.legacy.digest(val_path),
        detector=dict(model='StandardScaler + LogisticRegression', C=1., solver='lbfgs', max_iter=1000, seed=20261008),
        rules=['detector', 'detector_times_msp'],
        calibration='February4000 known samples,10th quantile(method=lower); no monthly fitting or selection.',
        protocol='Freeze improved teacher/student seed42; fit two linear heads on fixedJanuary20k; same1000ms inputs. Reuse saved classifier predictions/MSP and compare both fixed rejection rules.',
        execution=dict(device='cpu', threads=1, inference_batch=8, feature_chunk=4096),
        source_sha256={Path(p).name:runner.legacy.digest(p) for p in [__file__, runner.__file__, teacher_lab.__file__, g.__file__, student_width4.__file__,
            __import__('run_frozen_rejector').__file__, __import__('run_joint_rejection').__file__, __import__('run_one_second_input').__file__,
            __import__('run_monthly_open_set').__file__, __import__('analyze_matched_coverage').__file__]},
        limitations=['SameCESNETnetwork, already observed cohorts, seed42 only; not independent validation.',
            'January training exposes all outside categories; not unseen-class detection.',
            'Detector times MSP is a ranking heuristic, not calibrated joint probability.',
            'Exact-input exclusion changes composition and does not remove near duplicates.'])
    if (report / 'plan.json').exists(): assert READ(report / 'plan.json') == plan
    else: runner.atomic_json(report / 'plan.json', plan)
    train = read_npz(train_path); val = read_npz(val_path)
    assert len(train['y']) == 20000 and (train['y'] >= 0).sum() == 10000
    assert np.char.startswith(train['date'], '202501').all() and not np.intersect1d(train['id'], val['id']).size
    train['X'] = crop(train['X'])[0]; val['X'] = crop(val['X'])[0]
    train_keys = np.unique(input_keys(train['X']))
    names = READ(root / 'rejector_data/data_manifest.json')['app_names']; rows = []
    with student_width4.enabled():
        for candidate in selected:
            label = candidate['name']; directory = report / label; directory.mkdir(exist_ok=True)
            result_path = directory / 'result.json'
            if result_path.exists():
                result = READ(result_path)
                assert all(runner.legacy.digest(directory / p) == h for p, h in result['artifacts'].items())
                rows.append(result); continue
            runner.atomic_json(report / 'progress.json', dict(status='fitting', model=label, completed=len(rows)))
            model, config, run = load_candidate(root, candidate)
            tx, _ = cpu_features(model, train['X'], config)
            params, iterations = fit_detector(tx, (train['y'] >= 0).astype(np.int64)); del tx
            np.savez_compressed(directory / 'detector.npz', **params)
            params = read_npz(directory / 'detector.npz')
            vx, logits = cpu_features(model, val['X'], config)
            expected = read_npz(run / 'validation_predictions.npz')
            assert np.array_equal(val['y'], expected['y']) and np.array_equal(logits.argmax(1).numpy(), expected['pred'])
            vk = probability(vx, params); vmsp = g.confidence(logits, candidate['calibration']['temperature']); del vx
            val_scores = {'detector': vk, 'detector_times_msp': joint_score(vk, vmsp)}
            thresholds = {name:float(np.quantile(s, .1, method='lower')) for name, s in val_scores.items()}
            np.savez_compressed(directory / 'validation_predictions.npz', id=val['id'], y=val['y'], pred=expected['pred'],
                msp=vmsp, **val_scores)
            result = dict(label=label, checkpoint_sha256=candidate['checkpoint_sha256'], feature_dimension=len(params['coef']),
                iterations=iterations, calibration={k:dict(threshold=t, known_retention=float((val_scores[k] >= t).mean())) for k,t in thresholds.items()}, months={})
            for ref in [r for r in references if r['label'] == label]:
                month = ref['month']; folder = directory / month; folder.mkdir(exist_ok=True)
                runner.atomic_json(report / 'progress.json', dict(status='evaluating', model=label, month=month, completed=len(rows)))
                source = root / ('historical_open_set/cohort.npz' if month == '202410' else f'evaluation/open_set_{month}.npz')
                assert runner.legacy.digest(source) == ref['cohort_sha256']
                data = read_npz(source); data['X'] = crop(data['X'])[0]
                assert not np.intersect1d(train['id'], data['id']).size
                baseline_path = root / ref['path']; assert runner.legacy.digest(baseline_path) == ref['predictions_sha256']
                baseline = read_npz(baseline_path)
                assert all(np.array_equal(baseline[k], data[k]) for k in ['id', 'y'])
                detector_chunks, pred_chunks = [], []
                for start in range(0, len(data['y']), 4096):
                    ex, elogits = cpu_features(model, data['X'][start:start+4096], config)
                    detector_chunks.append(probability(ex, params)); pred_chunks.append(elogits.argmax(1).numpy())
                knownness = np.concatenate(detector_chunks); inferred = np.concatenate(pred_chunks)
                agreement = float(np.mean(inferred == baseline['pred'])); assert agreement >= .99999
                scores = {'detector':knownness, 'detector_times_msp':joint_score(knownness, baseline['confidence'])}
                matches = np.isin(input_keys(data['X']), train_keys)
                masks = {'all':np.ones(len(matches), bool), 'without_exact_rejector_train_inputs':~matches}
                if month == '202410':
                    prior_mask = read_npz(root / 'historical_open_set/input_matches.npz')
                    assert np.array_equal(prior_mask['id'], data['id'])
                    masks['without_exact_development_inputs'] = ~prior_mask['matches']
                np.savez_compressed(folder / 'predictions.npz', id=data['id'], y=data['y'], pred=baseline['pred'],
                    msp=baseline['confidence'], matches_rejector_input=matches, **scores)
                monthly = dict(cpu_classifier_argmax_agreement=agreement, groups={})
                for group, mask in masks.items():
                    y = data['y'][mask]; app = data['app'][mask]; pred = baseline['pred'][mask]
                    known = y >= 0; named = (~known) & ~np.isin(app, [0, 51, 52]); relevant = known | named
                    monthly['groups'][group] = {}
                    for method, score in {'msp':baseline['confidence'], **scores}.items():
                        threshold = candidate['calibration']['rejection_threshold'] if method == 'msp' else thresholds[method]
                        entry = summarize(data, baseline['pred'], score, threshold, names, mask)
                        entry['named_auroc'] = float(roc_auc_score(known[relevant], score[mask][relevant]))
                        entry['matched'] = [matched_retention(y, pred, score[mask], app, q) for q in TARGETS]
                        monthly['groups'][group][method] = entry
                result['months'][month] = monthly; runner.atomic_json(folder / 'metrics.json', monthly)
                print('DEADLINE_REJECTOR_MONTH', json.dumps(dict(label=label, month=month, cpu_agreement=agreement,
                    methods={k:dict(known_retention=v['operating']['known_coverage'], accepted_known_accuracy=v['operating']['accepted_known_accuracy'],
                        named_far=v['breakdown']['named_unknown_apps']['accept_rate'], named_auroc=v['named_auroc'], named_far_at90=v['matched'][2]['named_false_accept'])
                        for k,v in monthly['groups']['all'].items()})), flush=True)
            assert runner.legacy.digest(run / 'best.pt') == candidate['checkpoint_sha256']
            result['artifacts'] = {str(p.relative_to(directory)):runner.legacy.digest(p) for p in directory.rglob('*.npz')}
            runner.atomic_json(result_path, result); rows.append(result)
            runner.atomic_json(report / 'summary.json', dict(status='running', plan=plan, rows=rows))
    runner.atomic_json(report / 'summary.json', dict(status='stage_complete', plan=plan, rows=rows))
    runner.atomic_json(report / 'progress.json', dict(status='stage_complete', completed=2))
    print('DEADLINE_REJECTOR_COMPLETE', 2, flush=True)


def self_check(root):
    selected, _ = setup(root); val = read_npz(root / 'data/validation.npz'); raw = crop(val['X'][:128])[0]
    with student_width4.enabled():
        for candidate in selected:
            model, config, _ = load_candidate(root, candidate)
            features, logits = cpu_features(model, raw, config)
            expected = g.scores(model, raw, config, 'cpu', batch=8)
            torch.testing.assert_close(logits, expected, atol=1e-7, rtol=1e-6)
            assert torch.equal(logits.argmax(1), expected.argmax(1)) and features.shape[0] == 128
            assert not any(p.requires_grad for p in model.parameters())
            print('PASS:', candidate['name'], 'frozen feature/head path matches direct inference', features.shape)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--self-check', action='store_true'); args = parser.parse_args()
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
    root = Path(__file__).resolve().parent
    if args.self_check: self_check(root)
    else: main(root)
