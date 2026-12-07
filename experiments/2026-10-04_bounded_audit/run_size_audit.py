"""Bounded, inference-only SIZE audit of the original n200 checkpoints.

Run --prepare first to save the comparison contract before any full evaluation.
Uses existing February predictions for unmodified baselines after a small replay.
Never fits parameters, writes checkpoints, selects a model, or resumes research.
"""
import argparse
import ast
import copy
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import sys
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LAB = ROOT / 'experiments/2026-10-01_autoloop'
WORK = ROOT / 'experiments/2026-09-30_a100/results'
OFFICIAL = ROOT / 'research/2026-09-22_plan_support/reference/tc_transfer_model_utils.py'
sys.path[:0] = [str(LAB), str(ROOT / 'research/2026-09-22_plan_support/checks')]
import generalization_lab as g

SEEDS = [42, 43, 44]
VARIANTS = ['baseline', 'size0.95', 'size1.05']


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def relative(path):
    return str(Path(path).resolve().relative_to(ROOT))


def prepare():
    files = [WORK / 'validation.npz', WORK / 'data_manifest.json', OFFICIAL,
             LAB / 'generalization_lab.py', LAB / 'runner.py', LAB / 'teacher_lab.py',
             LAB / 'pilot_train.py', Path(__file__)]
    for seed in SEEDS:
        for arm in ['M1', 'M2']:
            run = WORK / f'runs/seed{seed}_n200/{arm}'
            files += [run / name for name in ['best.pt', 'config.json', 'metrics.json', 'validation_predictions.npz']]
    plan = dict(
        scope='n200 원래 M1/M2 3시드와 M2 사후 공식 보정만 확인하고 종료',
        training_runs=0, new_captures=0, new_model_selection=False,
        seeds=SEEDS, arms=['M1', 'M2', 'M2_posthoc_B'], variants=VARIANTS,
        evaluation='기존 2월 4000개 전체. 반복 사용된 개발 검증이며 독립 최종 시험이 아님.',
        excluded='C, M1 보정, P1/P2, 학생, n5000, 3월 추가 평가, 재학습, 새로운 수집',
        metric='20개 클래스 macro-F1, 시드별 원본/교란 절대값 및 대응 차이(%p), 평균과 표본 SD',
        perturbation='기존 generalization_lab.perturb 재사용: raw FP32 → np.rint(SIZE×factor) → DIR 패딩 복원 → 공식 clip. 첫 패킷도 적용.',
        B='보관된 공식 replace_unseen_packet_embeddings 함수를 그대로 추출, threshold=1, small_packets_replace_with=0. 미세조정 후 모델의 메모리 복사본에만 적용.',
        interpretation=['정상 성능 하락으로 붕괴 폭이 작아진 것을 회복이라고 판정하지 않는다.',
                        'B−M2의 원본/교란 성능을 각각 보고하며 구현 오류·사전학습·표현 구조의 인과 원인을 확정하지 않는다.',
                        'M2−M1은 해당 학습 레시피의 관측 차이이며 시작 성능과 최적화 차이의 영향을 포함한다.',
                        '미관측/희소 비율은 저장된 공개 사전학습 히스토그램 기준이다. 미세조정 학습 이력이나 실제 환경 타당성을 뜻하지 않는다.'],
        baseline_reuse='기존 y/pred와 클래스별 4개(총80개) CPU 재생 일치 확인 후 원본 6행 재사용. 불일치 시 중단하여 원인 확인.',
        input_overlap='기존 검증 4000개 분포를 유지. 이 감사에서 중복 제외로 표본을 재선택하지 않음.',
        stop='27개 조건 결과와 기존 프로토콜 감사 내용을 기존 HTML에 추가하면 종료. 연구 자동 재개 없음.',
        inputs={relative(p): sha(p) for p in files})
    path = HERE / 'size_plan.json'
    if path.exists():
        assert json.loads(path.read_text()) == plan, 'Existing plan differs; do not overwrite the evaluation contract'
    else:
        write(path, plan)
    print(json.dumps(dict(prepared=str(path), conditions=27, cached_baselines=6, missing_full_inferences=21)))


def official_function():
    tree = ast.parse(OFFICIAL.read_text())
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'replace_unseen_packet_embeddings')
    # Execute the exact archived function without importing unrelated training modules.
    env = dict(pd=pd)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(OFFICIAL), 'exec'), env)
    return env[node.name]


def coverage(raw, hist, variant):
    x = g.runner.clip(g.perturb(raw, variant, np.random.default_rng(0)))
    mask = raw[:, 1] != 0
    sizes = x[:, 2].astype(np.int64)
    result = dict(variant=variant, valid_packets=int(mask.sum()))
    for name, threshold in [('unseen', 1), ('rare', 100)]:
        affected = (hist[sizes] < threshold) & mask
        result[name + '_packet_fraction'] = float(affected.sum() / mask.sum())
        result[name + '_flow_fraction'] = float(affected.any(axis=1).mean())
    return result


def run():
    plan = json.loads((HERE / 'size_plan.json').read_text())
    for name, digest in plan['inputs'].items():
        assert sha(ROOT / name) == digest, f'Input changed: {name}'
    torch.set_num_threads(2)
    torch.backends.nnpack.set_flags(False)
    data = np.load(WORK / 'validation.npz', allow_pickle=False)
    raw, y = data['X'], data['y']
    manifest = json.loads((WORK / 'data_manifest.json').read_text())
    assert sha(WORK / 'validation.npz') == manifest['artifacts']['validation.npz']
    labels = np.arange(len(manifest['classes']))
    assert len(y) == 4000 and len(labels) == 20
    replay = np.concatenate([np.flatnonzero(y == c)[:4] for c in labels])
    records, replay_checks, histograms, mutations = [], [], [], []
    outputs = HERE / 'predictions'
    outputs.mkdir(exist_ok=True)
    replace = official_function()
    started = time.monotonic()
    public_hist = None

    def record(seed, arm, variant, predictions, source, duration):
        destination = outputs / f'seed{seed}_{arm}_{variant}.npz'
        np.savez_compressed(destination, id=data['id'], y=y, pred=predictions)
        row = dict(seed=seed, model=arm, variant=variant,
                   f1=float(f1_score(y, predictions, labels=labels, average='macro', zero_division=0)),
                   rows=len(y), source=source, elapsed_seconds=duration,
                   predictions=relative(destination), predictions_sha256=sha(destination))
        records.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)

    for seed in SEEDS:
        for arm in ['M1', 'M2']:
            run_dir = WORK / f'runs/seed{seed}_n200/{arm}'
            model, config, metrics = g.load_run(WORK, run_dir, device='cpu')
            model.requires_grad_(False)
            old = np.load(run_dir / 'validation_predictions.npz', allow_pickle=False)
            assert np.array_equal(y, old['y'])
            replay_pred = g.scores(model, raw[replay], config, 'cpu', batch=128).argmax(1).numpy()
            mismatch = int(np.count_nonzero(replay_pred != old['pred'][replay]))
            replay_checks.append(dict(seed=seed, model=arm, rows=len(replay), mismatches=mismatch))
            assert mismatch == 0, 'Cached prediction replay mismatch; investigate before continuing'
            cached_f1 = f1_score(y, old['pred'], labels=labels, average='macro', zero_division=0)
            assert abs(cached_f1 - metrics['val']['macro_f1']) < 1e-10
            hist = model.backbone.psizes_hist.cpu().numpy().copy()
            histograms.append(dict(seed=seed, model=arm, total=int(hist.sum()),
                                   unseen_middle=int((hist[100:1250] == 0).sum()),
                                   rare_middle=int((hist[100:1250] < 100).sum())))
            record(seed, arm, 'baseline', old['pred'], relative(run_dir / 'validation_predictions.npz'), 0.)
            for variant in VARIANTS[1:]:
                tic = time.monotonic()
                pred = g.scores(model, raw, config, 'cpu', variant=variant, batch=256).argmax(1).numpy()
                record(seed, arm, variant, pred, 'new CPU inference; saved checkpoint', time.monotonic() - tic)
            if arm == 'M2':
                if public_hist is None:
                    public_hist = hist
                assert np.array_equal(hist, public_hist)
                assert not (hist[100:1250] == 0).any(), 'C would no longer be redundant'
                corrected = copy.deepcopy(model)
                with torch.no_grad():
                    replace(SimpleNamespace(backbone_model=corrected.backbone), replace_threshold=1,
                            small_packets_replace_with=0, silent=True)
                before = model.state_dict()
                changed_keys = [k for k, v in corrected.state_dict().items() if not torch.equal(v, before[k])]
                assert changed_keys == ['backbone.packet_size_nn_embedding.weight']
                a = model.backbone.packet_size_nn_embedding.weight
                b = corrected.backbone.packet_size_nn_embedding.weight
                changed = torch.nonzero((a != b).any(dim=1)).flatten().tolist()
                mutations.append(dict(seed=seed, changed_keys=changed_keys, changed_size_indices=changed))
                for variant in VARIANTS:
                    tic = time.monotonic()
                    pred = g.scores(corrected, raw, config, 'cpu', variant=variant, batch=256).argmax(1).numpy()
                    record(seed, 'M2_posthoc_B', variant, pred, 'new CPU inference; in-memory posthoc correction', time.monotonic() - tic)

    means = []
    for arm in ['M1', 'M2', 'M2_posthoc_B']:
        for variant in VARIANTS:
            values = [r['f1'] for r in records if r['model'] == arm and r['variant'] == variant]
            means.append(dict(model=arm, variant=variant, mean=float(np.mean(values)), sd=float(np.std(values, ddof=1))))
    paired = []
    for seed in SEEDS:
        lookup = {(r['model'], r['variant']): r['f1'] for r in records if r['seed'] == seed}
        for variant in VARIANTS:
            paired.append(dict(seed=seed, variant=variant,
                               M2_minus_M1_pp=100 * (lookup['M2', variant] - lookup['M1', variant]),
                               B_minus_M2_pp=100 * (lookup['M2_posthoc_B', variant] - lookup['M2', variant])))
    for name, digest in plan['inputs'].items():
        assert sha(ROOT / name) == digest, f'Source modified: {name}'
    result = dict(status='complete', training_runs=0, full_inference_conditions=21, reused_conditions=6,
                  rows=records, means=means, paired=paired, replay_checks=replay_checks,
                  histograms=histograms, embedding_changes=mutations,
                  coverage=[coverage(raw, public_hist, v) for v in VARIANTS],
                  environment=dict(device='local CPU', threads=2, nnpack=False, python=sys.version,
                                   platform=platform.platform(), torch=torch.__version__, numpy=np.__version__,
                                   cesnet_models=importlib.metadata.version('cesnet-models')),
                  elapsed_seconds=time.monotonic() - started, plan_sha256=sha(HERE / 'size_plan.json'),
                  source_files_unchanged=True, scope_limit='February development validation only; no causal verdict or real-network robustness claim')
    write(HERE / 'size_results.json', result)
    print(json.dumps(dict(status='complete', means=means, elapsed_seconds=result['elapsed_seconds']), ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--prepare', action='store_true')
    args = parser.parse_args()
    prepare() if args.prepare else run()
