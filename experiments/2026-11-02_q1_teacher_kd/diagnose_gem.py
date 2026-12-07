"""Isolated CUDA backward diagnostics: never steps an optimizer or edits a fit."""
import contextlib
from datetime import datetime, timezone
import fcntl
import io
import json
import math
from pathlib import Path
import traceback
import types

import torch
from torch.nn import functional as F

import campaign as c
from models import make_model, augment, weighted_loss


def stable_pool(x, p, eps):
    # Same generalized mean, output_size=1, calculated in the log domain.
    return ((torch.logsumexp(x.clamp(min=eps).log() * p, dim=-1,
                             keepdim=True) - math.log(x.shape[-1])) / p).exp()


def stable_forward(self, x):
    assert self.output_size == 1
    return stable_pool(x, self.p, self.eps)


def numbers(value):
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().reshape(-1).tolist()
    return [float(v) if math.isfinite(float(v)) else str(float(v)) for v in value]


def pool_probe(x, p, eps, label):
    output = {"label": label, "shape": list(x.shape), "p": numbers(p), "eps": eps}
    with torch.no_grad():
        powers = x.clamp(min=eps).pow(p)
        output.update(power_zeros=int((powers == 0).sum()),
                      power_subnormal_nonzero=int(((powers > 0) &
                          (powers < torch.finfo(powers.dtype).tiny)).sum()),
                      channels_all_at_eps=int((x <= eps).all(-1).sum()))
        reference = stable_pool(x.double(), p.double(), eps)
    for name, operation in [
        ("original", lambda xx, pp: F.adaptive_avg_pool1d(
            xx.clamp(min=eps).pow(pp), 1).pow(1. / pp)),
        ("log_domain", lambda xx, pp: stable_pool(xx, pp, eps)),
    ]:
        xx = x.detach().clone().requires_grad_(True)
        pp = p.detach().clone().requires_grad_(True)
        yy = operation(xx, pp)
        yy.sum().backward()
        output[name] = dict(forward_finite=bool(torch.isfinite(yy).all()),
                            input_grad_finite=bool(torch.isfinite(xx.grad).all()),
                            p_grad_finite=bool(torch.isfinite(pp.grad).all()),
                            p_grad=numbers(pp.grad),
                            output_min=float(yy.min()), output_max=float(yy.max()),
                            max_abs_error_vs_float64=float((yy.double()-reference).abs().max()))
    return output


def main():
    root = Path(__file__).resolve().parent
    # Exclusive non-mutating locks prove no formal learner or supervisor owns this run.
    locks = []
    for path in [root / '.supervisor.lock', root / 'results/.campaign.lock']:
        handle = path.open('r')
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        locks.append(handle)
    protocol = json.loads((root / 'protocol.json').read_text())
    status = json.loads((root / 'results/status.json').read_text())
    assert status['state'] == 'failed', status['state']
    job = next(j for j in protocol['jobs'] if j['id'] == status['active_job'])
    assert job['variant'] == 'teacher'
    checkpoint = root / 'results' / job['id'] / 'resume.pt'
    before = c.digest(checkpoint)
    payload = torch.load(checkpoint, map_location='cpu', weights_only=True)
    assert torch.cuda.is_available() and 'A100' in torch.cuda.get_device_name()
    c.configure_cuda()
    classes = len(protocol['cohorts'][job['cohort']]['classes'])
    train, _, _ = c.load_inputs(job, protocol)
    cursor = payload['cursor']
    batch_size = int(protocol['training']['batch_size'])
    permutation = torch.randperm(len(train['y']), generator=torch.Generator().manual_seed(
        int(job['seed']) * 100000 + cursor['epoch']))
    ii = permutation.split(batch_size)[cursor['next_batch']]
    x = torch.tensor(train['X'][ii.numpy()], dtype=torch.float32, device='cuda')
    y = torch.tensor(train['y'][ii.numpy()], dtype=torch.long, device='cuda')
    _, weights = c.class_weights(train['y'], classes)
    weights = torch.tensor(weights, device='cuda')
    report = dict(created_utc=datetime.now(timezone.utc).isoformat(), job=job['id'],
                  checkpoint_sha256=before, cursor=cursor, identity=c.current_identity(),
                  model_nonfinite=[n for n, t in payload['model'].items()
                      if t.is_floating_point() and not bool(torch.isfinite(t).all())],
                  optimizer_steps=0, formal_results_modified=False,
                  replay_note='Same next-batch indices. Exception checkpoint RNG was saved AFTER failed forward/backward; the original failed augmentation/dropout cannot be claimed to replay exactly. Both diagnostic attempts use this identical saved RNG.')
    captured = {}
    for label in ['original', 'log_domain']:
        model = make_model(classes, 'teacher', int(job['seed']))
        model.load_state_dict(payload['model'], strict=True)
        model.cuda().train()
        pool = model.backbone.cnn_ppi_global_pool[0]
        assert pool.__class__.__name__ == 'AdaptiveGeM' and pool.output_size == 1
        report['pool'] = dict(p=numbers(pool.p), eps=pool.eps,
                              float32_smallest_normal=torch.finfo(torch.float32).tiny)
        hook = pool.register_forward_pre_hook(
            lambda module, args: captured.update(x=args[0].detach().clone()))
        if label == 'log_domain':
            pool.forward = types.MethodType(stable_forward, pool)
        torch.set_rng_state(payload['rng_cpu'])
        torch.cuda.set_rng_state_all(payload['rng_cuda'])
        generator = torch.Generator(device='cuda')
        generator.set_state(payload['rng_augmentation'])
        messages = io.StringIO()
        attempt = {}
        try:
            with contextlib.redirect_stderr(messages), torch.autograd.detect_anomaly(check_nan=True):
                xp = augment(x, generator)
                logits = model(xp)
                loss = weighted_loss(logits, y, weights)
                attempt.update(loss=float(loss), logits_finite=bool(torch.isfinite(logits).all()))
                loss.backward()
            attempt['backward_succeeded'] = True
        except Exception:
            attempt.update(backward_succeeded=False, error=traceback.format_exc())
        attempt['anomaly_details'] = messages.getvalue()
        attempt['nonfinite_gradients'] = [name for name, parameter in model.named_parameters()
            if parameter.grad is not None and not bool(torch.isfinite(parameter.grad).all())]
        attempt['gradient_tensors_present'] = sum(p.grad is not None for p in model.parameters())
        report[label] = attempt
        if label == 'original' and 'x' in captured:
            report['observed_pool_probe'] = pool_probe(captured['x'], pool.p, pool.eps, 'captured_checkpoint_batch_features')
            synthetic = torch.full((2, 3, captured['x'].shape[-1]), -1., device='cuda')
            report['all_clamped_channel_probe'] = pool_probe(synthetic, pool.p, pool.eps, 'all_clamped_synthetic_channels_no_model_update')
        hook.remove()
        del model
    assert c.digest(checkpoint) == before, 'Diagnostic must not modify source checkpoint'
    destination = root / 'failures' / ('gem_diagnostic_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ'))
    destination.mkdir(parents=True, exist_ok=False)
    (destination / 'diagnosis.json').write_text(json.dumps(report, ensure_ascii=False, indent=2,
                                                         allow_nan=False) + '\n')
    summary = {k: v for k, v in report.items() if k not in ['identity']}
    for label in ['original', 'log_domain']:
        summary[label] = {k: v for k, v in report[label].items() if k != 'anomaly_details'}
    print('GEM_DIAGNOSIS', json.dumps(summary, ensure_ascii=False, allow_nan=False), flush=True)
    print('GEM_DIAGNOSIS_FILE', str(destination / 'diagnosis.json'), flush=True)


if __name__ == '__main__':
    main()
