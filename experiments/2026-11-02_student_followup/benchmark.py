"""CPU1 inference costs for the frozen follow-up campaign; never fits a model.

Run only after recovery and monthly evaluation. --smoke checks the measurement
functions on synthetic inputs without writing campaign measurements.
"""
import argparse
import hashlib
import json
import platform
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from evaluate import (array_digest, digest, dump, expected_runs, gpu_lock,
                      load_model, summaries, validate_frozen_sources)
from followup_models import make_model
from prefix_stats import prefix_statistics

HERE = Path(__file__).resolve().parent
POLICY = dict(warmup_calls=10, rounds=2,
              repetitions={'1': 100, '128': 15},
              sample_seed='20261101 + training seed', sample_rows=128,
              aggregation='Median of two round-mean batch times; not a per-call percentile',
              forward_scope='Canonical PPI and standardized summary tensors already resident on CPU; includes all model-internal deterministic input transforms and feature branches; excludes external summary extraction, I/O, packet waiting and capture.',
              prefix_extra_scope='Separate prefix37 extraction timing includes NumPy feature computation and train-fitted standardization. Separate combined timing also includes torch.from_numpy wrapping and forward. These are supplementary; primary forward remains comparable to the previous campaign.',
              memory_scope='Tensor/parameter byte counts and serialized checkpoint file bytes only; no RSS or allocator peak measurement.')


def configure_threads():
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)


def state_digest(model):
    h = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        h.update(name.encode())
        h.update(str((value.dtype, tuple(value.shape))).encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def measure(call, batch, repeats, warmup=10, rounds=2):
    for _ in range(warmup):
        call()
    timings = []
    for _ in range(rounds):
        start = time.perf_counter_ns()
        for _ in range(repeats):
            call()
        timings.append((time.perf_counter_ns()-start)/repeats/1e6)
    median = float(np.median(timings))
    return dict(round_mean_batch_ms=timings, median_batch_ms=median,
                median_ms_per_flow=median/batch,
                flows_per_second=1000*batch/median,
                repeats_per_round=repeats, rounds=rounds, warmup_calls=warmup)


def weights(model):
    parameters = sum(p.numel() for p in model.parameters())
    active = sum(p.numel() for name, p in model.named_parameters()
                 if not name.startswith('projection.'))
    state = model.state_dict()
    return dict(parameters=parameters, inference_parameters=active,
                training_adapter_parameters=parameters-active,
                float32_parameter_bytes=parameters*4,
                stored_float32_parameter_bytes=parameters*4,
                deployment_float32_parameter_bytes=active*4,
                stored_state_tensor_bytes=sum(p.numel()*p.element_size() for p in state.values()),
                deployment_state_tensor_bytes=sum(p.numel()*p.element_size() for n, p in state.items()
                                                  if not n.startswith('projection.')),
                deployment_weight_note='Exclude only projection.*: the auxiliary KD adapter is retained in the research checkpoint but never called by logits-only inference. Deployment bytes are tensor totals, not an exported file or process RAM.')


@torch.inference_mode()
def benchmark_model(model, x_array, stats, fitted):
    if model.training or any(p.device.type != 'cpu' for p in model.parameters()):
        raise ValueError('Benchmark requires an eval-mode CPU model')
    if x_array.shape != (128, 3, 30):
        raise ValueError('Need exactly 128 shared canonical benchmark flows')
    x = torch.tensor(x_array, dtype=torch.float32)
    s = None if stats is None else torch.tensor(stats, dtype=torch.float32)
    state_before, input_before = state_digest(model), array_digest(x_array)
    adapter_calls = []
    handle = None
    if hasattr(model, 'projection'):
        handle = model.projection.register_forward_hook(lambda *_: adapter_calls.append(True))
    try:
        if not torch.isfinite(model(x[:1], None if s is None else s[:1])).all():
            raise FloatingPointError('Nonfinite benchmark output')
    finally:
        if handle is not None:
            handle.remove()
    if adapter_calls:
        raise ValueError('Training-only projection unexpectedly used during inference')
    result = dict(forward={}, prefix_extraction={}, prefix_extraction_and_forward={})
    for batch, repeats in [(1, 100), (128, 15)]:
        a, b = x[:batch], None if s is None else s[:batch]
        timing = measure(lambda: model(a, b), batch, repeats)
        result['forward'][f'batch{batch}'] = timing
        # Preserve previous result field names for existing report consumers.
        result[f'batch{batch}_ms'] = timing['round_mean_batch_ms']
        result[f'batch{batch}_median_ms'] = timing['median_batch_ms']
        result[f'batch{batch}_ms_per_flow'] = timing['median_ms_per_flow']
        result[f'batch{batch}_flows_per_second'] = timing['flows_per_second']
        if fitted['variant'] == 'prefix_fullstats':
            source = x_array[:batch]
            def extract():
                return summaries(source, fitted, prefix_statistics(source))
            if not np.allclose(extract(), stats[:batch], rtol=0, atol=1e-6):
                raise ValueError('Timed extraction differs from supplied summary')
            result['prefix_extraction'][f'batch{batch}'] = measure(extract, batch, repeats)
            result['prefix_extraction_and_forward'][f'batch{batch}'] = measure(
                lambda: model(a, torch.from_numpy(extract())), batch, repeats)
    if state_digest(model) != state_before or array_digest(x_array) != input_before:
        raise ValueError('Inference benchmark changed model weights or caller input')
    result.update(weights(model))
    result.update(weights_unchanged=True, training_adapter_called=False)
    return result


def main():
    status = json.loads((HERE/'evaluation/status.json').read_text())
    protocol = json.loads((HERE/'protocol.json').read_text())
    if status.get('state') != 'completed' or status.get('completed') != protocol['planned_fits']*3:
        raise RuntimeError('Wait until the complete frozen monthly evaluation is finished')
    lock = gpu_lock()  # Shared with MPS evaluation/robustness; prevents concurrent timing.
    configure_threads()
    validate_frozen_sources()
    manifest = json.loads((HERE/'input_hashes.json').read_text())
    out = HERE/'cpu_benchmark'
    out.mkdir(exist_ok=True)
    environment = dict(device='CPU', threads=1, interop_threads=1,
                       torch=str(torch.__version__), numpy=str(np.__version__),
                       python=platform.python_version(), platform=platform.platform(),
                       machine=platform.machine(), torch_build_sha256=hashlib.sha256(torch.__config__.show().encode()).hexdigest())
    common = dict(protocol_sha256=digest(HERE/'protocol.json'), policy=POLICY,
                  environment=environment, code_hashes={p.name: digest(p) for p in
                    [Path(__file__), HERE/'evaluate.py', HERE/'followup_models.py', HERE/'prefix_stats.py']})
    rows = []
    start = time.time()
    try:
        for cohort in protocol['runs_by_cohort']:
            for variant, seed, run in expected_runs(protocol, cohort):
                model, fitted, checkpoint_hash = load_model(protocol, cohort, variant, seed)
                path = HERE/'inputs'/f'{cohort}_s{seed}.npz'
                source_hash = digest(path)
                if source_hash != manifest[str(path.relative_to(HERE))]:
                    raise ValueError(f'Frozen training input changed: {path}')
                with np.load(path, allow_pickle=False) as data:
                    if len(data['y']) < 128:
                        raise ValueError('Fewer than 128 benchmark examples')
                    ix = np.random.default_rng(20261101+seed).permutation(len(data['y']))[:128]
                    x = data['X'][ix].astype(np.float32)
                    ids = data['id'][ix]
                identity = dict(cohort=cohort, variant=variant, run=run, seed=seed,
                    checkpoint_sha256=checkpoint_hash, input_sha256=source_hash,
                    sample_ids=ids.tolist(), sample_id_sha256=array_digest(ids),
                    sample_ppi_sha256=array_digest(x), **common)
                destination = out/cohort/f'{run}.json'
                if destination.exists():
                    result = json.loads(destination.read_text())
                    if not result.get('completed') or any(result.get(k) != v for k, v in identity.items()):
                        raise ValueError(f'Existing benchmark identity differs; preserve it: {destination}')
                else:
                    s = summaries(x, fitted)
                    result = dict(completed=True, kd=fitted['kd'],
                        measured_utc=datetime.now(timezone.utc).isoformat(),
                        checkpoint_file_bytes=(HERE/'recovered'/cohort/run/'best.pt').stat().st_size,
                        **identity, **benchmark_model(model, x, s, fitted))
                    if result['parameters'] != fitted['parameters'] or result['inference_parameters'] != fitted['inference_parameters']:
                        raise ValueError('Parameter count differs from frozen training record')
                    dump(destination, result)
                rows.append(result)
                dump(out/'status.json', dict(state='running', completed=len(rows),
                    expected=protocol['planned_fits'], current=f'{cohort}/{run}', elapsed_seconds=time.time()-start))
                print(json.dumps(dict(cohort=cohort, run=run, completed=len(rows),
                     batch1_ms=result['batch1_median_ms'])), flush=True)
                del model
        if len(rows) != protocol['planned_fits']:
            raise ValueError('Benchmark run count differs from frozen protocol')
        dump(HERE/'cpu_benchmark.json', dict(completed=True, models=len(rows), expected=protocol['planned_fits'],
            **environment, scope=POLICY['forward_scope'], policy=POLICY,
            code_hashes=common['code_hashes'], protocol_sha256=common['protocol_sha256'],
            records=rows, elapsed_seconds=time.time()-start))
        dump(out/'status.json', dict(state='completed', completed=len(rows), expected=protocol['planned_fits'],
                                     elapsed_seconds=time.time()-start))
    except Exception:
        dump(out/'status.json', dict(state='failed', completed=len(rows), expected=protocol['planned_fits'],
                                     reason=traceback.format_exc(), elapsed_seconds=time.time()-start))
        raise
    finally:
        lock.close()


def smoke():
    configure_threads()
    x = torch.zeros(2, 3, 30)
    x[:, 1] = 1
    x[:, 2] = 100
    model = make_model(20, 'baseline', 201).eval()
    before = state_digest(model)
    with torch.inference_mode():
        timing = measure(lambda: model(x[:1]), 1, 2, warmup=1, rounds=1)
        kd = make_model(20, 'hybrid_hierKD', 201).eval()
        count = weights(kd)
        assert count['inference_parameters'] == 32956 and count['parameters'] == 61628
        kd.projection.forward = lambda _: (_ for _ in ()).throw(AssertionError('Adapter used'))
        assert torch.isfinite(kd(x)).all()
        prefix = make_model(20, 'prefix_fullstats', 201).eval()
        raw = prefix_statistics(x.numpy())
        stats = summaries(x.numpy(), dict(variant='prefix_fullstats', prefix_mean=[0.]*37, prefix_std=[1.]*37), raw)
        assert torch.isfinite(prefix(x, torch.from_numpy(stats))).all()
    assert state_digest(model) == before and timing['median_batch_ms'] > 0
    print(json.dumps(dict(smoke_passed=True, campaign_measurements_written=False,
                          inference_only=True, baseline_parameters=weights(model)['parameters'],
                          kd_parameters=count['parameters'], kd_deployment_parameters=count['inference_parameters'])))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    smoke() if args.smoke else main()
