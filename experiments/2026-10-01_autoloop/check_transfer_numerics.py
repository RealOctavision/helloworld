"""CPU reproduction of finite GeM output with a nonfinite exponent gradient.

This checks the installed CESNET implementation; it does not alter training.
"""
import argparse
import json

import torch
from cesnet_models.architectures.multimodal_cesnet_enhanced import AdaptiveGeM


def probe(p, dtype=torch.float32):
    pool = AdaptiveGeM(1, p=p, learnable_p=True).to(dtype=dtype)
    output = pool(torch.zeros(2, 3, 5, dtype=dtype))
    output.sum().backward()
    return dict(p=p, dtype=str(dtype), forward=float(output.flatten()[0].detach()),
                forward_finite=bool(torch.isfinite(output).all()),
                exponent_gradient_finite=bool(torch.isfinite(pool.p.grad).all()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', help='Optional encoder/teacher checkpoint to inspect')
    args = parser.parse_args()
    # First two p values were observed in masked-public encoder and failed-run best.pt.
    results = [probe(p) for p in [6.23935079574585, 7.268554210662842, 7.5, 8.]]
    stable = probe(8., torch.float64)
    assert results[-1]['forward_finite'] and not results[-1]['exponent_gradient_finite']
    assert stable['forward_finite'] and stable['exponent_gradient_finite']
    result = dict(torch_version=torch.__version__, cpu_probes=results, float64_probe=stable)
    if torch.set_flush_denormal(True):
        try:
            flushed = [probe(p) for p in [6.23935079574585, 7.268554210662842]]
            assert flushed[0]['exponent_gradient_finite']
            assert flushed[1]['forward_finite'] and not flushed[1]['exponent_gradient_finite']
            result['cpu_subnormal_flush_probes'] = flushed
        finally:
            torch.set_flush_denormal(False)
    if args.checkpoint:
        state = torch.load(args.checkpoint, weights_only=True, map_location='cpu')
        result['checkpoint'] = dict(path=args.checkpoint,
            nonfinite_keys=[key for key, value in state.items() if not torch.isfinite(value).all()],
            gem_exponents={key: value.tolist() for key, value in state.items()
                           if key.endswith('cnn_ppi_global_pool.0.p')},
            minimum_running_variance=min(float(value.min()) for key, value in state.items()
                                         if key.endswith('running_var')))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
