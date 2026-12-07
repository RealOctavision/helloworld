"""Frozen representation 1-NN evaluation. No optimizer and no gradient fitting.

Public pretraining is transfer-without-finetuning. M2/student representations are
already supervised on the same support labels and are explicitly distinguished.
"""
from pathlib import Path
import argparse
import hashlib
import importlib.util
import json
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

from teacher_features import HERE, ROOT, PREVIOUS, LEGACY, load_teacher, digest, dump
sys.path.insert(0, str(LEGACY))
from data import exact_keys, contains

spec = importlib.util.spec_from_file_location('previous_student_variants', PREVIOUS / 'student_variants.py')
previous_models = importlib.util.module_from_spec(spec)
spec.loader.exec_module(previous_models)
METHODS = ['public448', 'finetuned_M2_448', 'student_baseline64', 'student_embedding64', 'raw_first10_L1']


def metrics(y, p, classes):
    cm = np.bincount(y * classes + p, minlength=classes * classes).reshape(classes, classes)
    support = cm.sum(1)
    den = cm.sum(0) + support
    f1 = np.divide(2 * cm.diagonal(), den, out=np.zeros(classes), where=den > 0)
    balanced = np.divide(cm, support[:, None], out=np.zeros_like(cm, dtype=float), where=support[:, None] > 0)
    bden = balanced.sum(0) + balanced.sum(1)
    bf1 = np.divide(2 * balanced.diagonal(), bden, out=np.zeros(classes), where=bden > 0)
    return dict(n=len(y), accuracy=float(np.mean(y == p)), macro_f1=float(f1.mean()),
                uniform_macro_f1=float(bf1.mean()), balanced_accuracy=float(balanced.diagonal().mean()),
                recall=balanced.diagonal().tolist(), per_class_f1=f1.tolist(),
                confusion=cm.tolist(), support=support.tolist())


def raw_features(x):
    """tc-transfer default coordinates, all multiplied by 10 for exact sums.

    The positive common factor cannot change L1 neighbors. Integer-valued input
    distances remain exactly representable in FP32, avoiding .1 roundoff ties.
    """
    x = x[:, :, :10].float()
    return torch.cat([x[:, 1] * 10, x[:, 2].clamp(0, 1500) * 10, x[:, 0].clamp(0, 1000)], 1)


class Representation:
    def __init__(self, cohort, seed, method, device):
        self.method, self.device, self.model = method, device, None
        self.hook = None
        self.pooled = None
        if method == 'raw_first10_L1':
            self.metadata = dict(source='raw_input_no_fitted_parameters', dimension=30,
                                 downstream_labels_used_to_fit_backbone=False,
                                 feature='first10; hstack(DIR,SIZEclip0..1500,IPTclip0..1000*.1)',
                                 numerical_distance_multiplier=10,
                                 numerical_note='Multiply all coordinates by10; identical mathematical L1 ordering, exactly representable integer distances')
        elif method in ['public448', 'finetuned_M2_448']:
            self.model, self.metadata = load_teacher(cohort, seed, public=method == 'public448')
            self.metadata.update(dimension=448, feature='global GeM pooling before feature refinement; L2 normalized')
        else:
            variant = 'baseline' if method == 'student_baseline64' else 'size_embedding'
            path = PREVIOUS / 'recovered' / cohort / f'{variant}_s{seed}' / 'best.pt'
            p = json.loads((PREVIOUS / 'protocol.json').read_text())
            self.model = previous_models.make_model(len(p['cohorts'][cohort]['classes']), variant, seed)
            self.model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True)['model'], strict=True)
            self.hook = self.model.head.register_forward_pre_hook(lambda _m, i: setattr(self, 'pooled', i[0]))
            self.metadata = dict(source='supervised_student_representation', checkpoint=str(path.relative_to(ROOT)),
                                 sha256=digest(path), dimension=64, downstream_labels_used_to_fit_backbone=True,
                                 feature='masked global mean before classifier; L2 normalized')
        if self.model is not None:
            self.model.to(device).eval().requires_grad_(False)

    @torch.inference_mode()
    def __call__(self, x):
        x = torch.as_tensor(x, dtype=torch.float32, device=self.device)
        if self.method == 'raw_first10_L1':
            return raw_features(x)
        if self.method in ['public448', 'finetuned_M2_448']:
            features = self.model.backbone.forward_features(x, None)
        else:
            self.model(x)
            features = self.pooled
        return F.normalize(features.float(), dim=1)

    def close(self):
        if self.hook is not None:
            self.hook.remove()


@torch.inference_mode()
def nearest(query, support, raw=False):
    # Source-ID-ascending support order makes exact ties deterministic.
    if raw:
        scores = -(query[:, None, :] - support[None, :, :]).abs().sum(-1)
    else:
        scores = query @ support.T
    val, idx = scores.max(1)
    second = scores.topk(2, dim=1).values[:, 1]
    return idx, val - second


@torch.inference_mode()
def benchmark_cpu(cohort):
    """Resident single-query end-to-end feature + nearest search; no fitting."""
    import platform
    import importlib.metadata
    out = HERE / 'knn'
    assert json.loads((out / 'status.json').read_text())['state'] == 'completed'
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    seed = 201
    tr = dict(np.load(PREVIOUS / 'inputs' / f'{cohort}_s{seed}.npz'))
    ev = dict(np.load(PREVIOUS / 'evaluation_inputs' / f'{cohort}_202501.npz'))
    order = np.argsort(tr['id'], kind='stable')
    indices = np.concatenate([np.flatnonzero(ev['y'] == c)[:5] for c in np.unique(ev['y'])])
    assert len(indices) == 100
    query_tensor = torch.as_tensor(ev['X'][indices], dtype=torch.float32)
    rows = []
    for method in METHODS:
        rep = Representation(cohort, seed, method, 'cpu')
        started = time.perf_counter()
        support = torch.cat([rep(tr['X'][order[i:i + 512]]) for i in range(0, len(order), 512)])
        support_seconds = time.perf_counter() - started
        raw = method == 'raw_first10_L1'
        def infer(x):
            q = rep(x)
            scores = -(q[:, None] - support[None]).abs().sum(-1) if raw else q @ support.T
            return scores.argmax(1)
        for i in range(10):
            infer(query_tensor[i:i + 1])
        rounds, predictions = [], []
        for _ in range(2):
            times, pred = [], []
            for i in range(100):
                started = time.perf_counter_ns()
                index = infer(query_tensor[i:i + 1])
                times.append((time.perf_counter_ns() - started) / 1e6)
                pred.append(int(tr['y'][order[int(index)]]))
            rounds.append(dict(mean_ms=float(np.mean(times)), median_ms=float(np.median(times)),
                               p95_ms=float(np.quantile(times, .95)), samples_ms=times))
            predictions.append(np.asarray(pred))
        gpu = np.load(out / cohort / '202501' / f'{method}_s{seed}' / 'predictions.npz')['predicted_label'][indices]
        rows.append(dict(method=method, seed=seed, rounds=rounds,
            round_mean_average_ms=float(np.mean([r['mean_ms'] for r in rounds])),
            support_encoding_seconds_excluded=support_seconds,
            support_n=len(order), support_dimension=support.shape[1],
            support_embedding_bytes=support.numel() * support.element_size(),
            support_id_and_label_bytes=tr['id'][order].nbytes + tr['y'][order].nbytes,
            loaded_model_parameter_count=0 if rep.model is None else sum(p.numel() for p in rep.model.parameters()),
            cpu_gpu_label_agreement=float(np.mean(predictions[0] == gpu)),
            two_round_prediction_agreement=float(np.mean(predictions[0] == predictions[1])),
            representation=rep.metadata))
        rep.close()
        print(json.dumps(dict(method=method, milliseconds=rows[-1]['round_mean_average_ms'],
                              support_bytes=rows[-1]['support_embedding_bytes'])), flush=True)
    dump(out / 'cpu_benchmark.json', dict(completed=True, device='CPU', intraop_threads=1, interop_threads=1,
        platform=platform.platform(), machine=platform.machine(), torch=str(torch.__version__),
        cesnet_models=importlib.metadata.version('cesnet-models'), cohort=cohort, seed=seed,
        query_ids=ev['id'][indices].tolist(), query_selection='First5 in each of20 January classes; 100 fixed actual rows',
        warmup=10, rounds=2, batch_size=1,
        includes='Canonical PPI already resident; fixed internal preprocessing, encoder forward, normalization, search4000 support vectors, argmax. Raw method uses fixed first10 transform and L1.',
        excludes='Initial support encoding, support loading, packet collection, disk IO, label lookup, tie diagnostics/top2 margin calculation. Not a RAM/RSS measurement.',
        interpretation='Same local machine only; separate from GPU batched evaluation time. 1-NN retains support embeddings and IDs/labels beyond encoder weights.', records=rows))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cohort', default='google_only20')
    parser.add_argument('--months', nargs='+', default=['202501', '202504', '202505'])
    parser.add_argument('--seeds', nargs='+', type=int, default=list(range(201, 206)))
    parser.add_argument('--methods', nargs='+', choices=METHODS, default=METHODS)
    parser.add_argument('--device', choices=['mps', 'cuda'], default='mps')
    parser.add_argument('--preflight', action='store_true', help='32 known queries only; does not produce performance results')
    parser.add_argument('--benchmark-cpu', action='store_true', help='Small single-thread inference benchmark after completed75 evaluations')
    args = parser.parse_args()
    if args.benchmark_cpu:
        benchmark_cpu(args.cohort)
        return
    assert torch.backends.mps.is_available() if args.device == 'mps' else torch.cuda.is_available()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    out = HERE / 'knn'
    out.mkdir(exist_ok=True)
    protocol = json.loads((PREVIOUS / 'protocol.json').read_text())
    classes = len(protocol['cohorts'][args.cohort]['classes'])
    starts = time.time()
    records, preflight = [], []
    populations = {}
    train_splits = {s: dict(np.load(PREVIOUS / 'inputs' / f'{args.cohort}_s{s}.npz')) for s in args.seeds}
    union_ids = np.concatenate([d['id'] for d in train_splits.values()])
    union_keys = np.unique(np.concatenate([exact_keys(d['X']) for d in train_splits.values()]))
    for month in args.months:
        path = PREVIOUS / 'evaluation_inputs' / f'{args.cohort}_{month}.npz'
        d = dict(np.load(path))
        id_overlap = len(np.intersect1d(union_ids, d['id']))
        ppi_overlap = int(contains(exact_keys(d['X']), union_keys).sum())
        assert id_overlap == ppi_overlap == 0, (month, id_overlap, ppi_overlap)
        populations[month] = dict(n=len(d['id']), source_sha256=digest(path), source_id_overlap=id_overlap,
                                  exact_ppi_overlap=ppi_overlap, source=str(path.relative_to(ROOT)))
        del d
    dump(out / 'protocol.json', dict(cohort=args.cohort, classes=protocol['cohorts'][args.cohort]['classes'],
        seeds=args.seeds, months=args.months, methods=args.methods, support_per_class=200,
        support_selection='Existing fixed January training IDs; source-ID ascending for tie handling',
        metric='Cosine similarity after L2 normalization; raw method L1 distance',
        query_selection='All original same-month and temporal nonoverlap populations; no new sampling',
        populations=populations, fitting_steps=0, device=args.device,
        preflight_only=args.preflight,
        sources=['https://arxiv.org/html/2502.12930v2#S5.SS1',
                 'https://github.com/CESNET/tc-transfer/blob/main/tc_transfer/input_space_baseline.py',
                 'https://github.com/CESNET/tc-transfer/blob/main/tc_transfer/model_utils.py'],
        limitations=['Only public448 is transfer without downstream backbone fitting.',
                    'M2 and student encoders already used these support labels during supervised training.',
                    'Previously inspected evaluation months; post-hoc diagnostic, not a blind transfer test.',
                    'This evaluates existing known-service splits, not the paper full cross-dataset protocol.']))
    for method in args.methods:
        for seed in args.seeds:
            tr = train_splits[seed]
            order = np.argsort(tr['id'], kind='stable')
            representation = Representation(args.cohort, seed, method, args.device)
            support = torch.cat([representation(tr['X'][order[i:i + 512]])
                                 for i in range(0, len(order), 512)])
            support_labels = tr['y'][order]
            support_ids = tr['id'][order]
            raw = method == 'raw_first10_L1'
            batch = 64 if raw else 512
            for month in args.months:
                dest = out / args.cohort / month / f'{method}_s{seed}'
                if (dest / 'metrics.json').exists() and not args.preflight:
                    existing = json.loads((dest / 'metrics.json').read_text())
                    assert existing['query_sha256'] == populations[month]['source_sha256']
                    assert existing['representation'] == representation.metadata
                    records.append(existing)
                    continue
                d = dict(np.load(PREVIOUS / 'evaluation_inputs' / f'{args.cohort}_{month}.npz'))
                start = time.time()
                if args.preflight:
                    query = representation(d['X'][:32])
                    idx, margin = nearest(query, support, raw)
                    cpu_idx, cpu_margin = nearest(query.cpu(), support.cpu(), raw)
                    # Inference-device roundoff may reorder near ties, so record instead of conceal it.
                    check = dict(method=method, seed=seed, month=month,
                                 gpu_cpu_nearest_agreement=float((idx.cpu() == cpu_idx).float().mean()),
                                 gpu_cpu_margin_max_error=float((margin.cpu() - cpu_margin).abs().max()),
                                 minimum_margin=float(margin.min()), dimension=support.shape[1],
                                 query32_seconds=time.time() - start)
                    assert check['gpu_cpu_nearest_agreement'] == 1.0 or not raw
                    preflight.append(check)
                    print(json.dumps(check), flush=True)
                    continue
                labels, nearest_ids, margins = [], [], []
                for i in range(0, len(d['id']), batch):
                    query = representation(d['X'][i:i + batch])
                    idx, margin = nearest(query, support, raw)
                    indices = idx.cpu().numpy()
                    labels.append(support_labels[indices])
                    nearest_ids.append(support_ids[indices])
                    margins.append(margin.cpu().numpy())
                predicted = np.concatenate(labels)
                margin = np.concatenate(margins)
                rec = dict(cohort=args.cohort, method=method, seed=seed, month=month,
                           representation=representation.metadata, support_n=len(order),
                           support_sha256=digest(PREVIOUS / 'inputs' / f'{args.cohort}_s{seed}.npz'),
                           query_sha256=populations[month]['source_sha256'],
                           query_count=len(predicted), distance='L1' if raw else 'cosine',
                           exact_ties=int((margin == 0).sum()), near_ties_1e_6=int((margin <= 1e-6).sum()),
                           elapsed_seconds=time.time() - start, **metrics(d['y'], predicted, classes))
                dest.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(dest / 'predictions.npz', id=d['id'], y=d['y'],
                                    predicted_label=predicted.astype('u1'),
                                    nearest_support_id=np.concatenate(nearest_ids), top2_margin=margin)
                rec['predictions_sha256'] = digest(dest / 'predictions.npz')
                dump(dest / 'metrics.json', rec)
                records.append(rec)
                dump(out / 'status.json', dict(state='running', completed=len(records),
                    expected=len(args.methods) * len(args.seeds) * len(args.months),
                    current=f'{method}/s{seed}/{month}', elapsed_seconds=time.time() - starts))
                print(json.dumps(dict(method=method, seed=seed, month=month, n=len(predicted),
                                      macro_f1=rec['uniform_macro_f1'], seconds=rec['elapsed_seconds'])), flush=True)
                del d
            representation.close()
            del representation, support
            if args.device == 'mps':
                torch.mps.empty_cache()
    if args.preflight:
        prior_path = out / 'preflight.json'
        prior = json.loads(prior_path.read_text())['checks'] if prior_path.exists() else []
        checks = {(r['method'], r['seed'], r['month']): r for r in prior}
        checks.update({(r['method'], r['seed'], r['month']): r for r in preflight})
        dump(prior_path, dict(passed=True, checks=list(checks.values()), inference_only=True))
    else:
        dump(out / 'results.json', dict(completed=True, records=records, inference_only=True,
                                      elapsed_seconds=time.time() - starts))
        dump(out / 'status.json', dict(state='completed', completed=len(records),
            expected=len(args.methods) * len(args.seeds) * len(args.months), elapsed_seconds=time.time() - starts))


if __name__ == '__main__':
    main()
