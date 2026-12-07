"""Inference for the physically stripped 53-class CNN: DIR,SIZE only."""
import argparse
from core import *


def canonical(x, physical=True):
    x = np.asarray(x)
    channels = 2 if physical else 3
    if x.ndim != 3 or x.shape[1:] != (channels, 30):
        raise ValueError(f'Expected [flows,{channels},30].')
    if not np.issubdtype(x.dtype, np.number) or not np.isfinite(x).all():
        raise ValueError('Input must be finite numeric values.')
    direction, size = (0, 1) if physical else (1, 2)
    if not np.isin(x[:, direction], [-1, 0, 1]).all():
        raise ValueError('DIR must be -1,0,+1; zero marks padding.')
    valid = x[:, direction] != 0
    if np.any(x[:, size][valid] <= 0) or np.any(x[:, size][valid] != np.floor(x[:, size][valid])):
        raise ValueError('Valid packet sizes must be positive integer byte counts.')
    if not physical and np.any((x[:, 0] < 0) & valid):
        raise ValueError('IPT must be nonnegative.')
    out = np.array(x, dtype='f4', copy=True)
    out[:, size] = np.clip(out[:, size], 1, 1500)
    if not physical:
        out[:, 0] = np.clip(out[:, 0], 0, 65000)
        out[:, 0, 0] = 0
    out *= valid[:, None, :]
    return out


def decisions(logits, bias_config, x, physical=True):
    bias = np.array(bias_config['bias'])
    if bias.ndim == 2:
        direction = 0 if physical else 1
        groups = np.searchsorted(bias_config['length_boundaries'],
                                 (x[:, direction] != 0).sum(1), side='left')
        bias = bias[groups]
    return (logits + bias).argmax(1).astype('i2')


class Predictor:
    def __init__(self, device='cpu', threads=4, variant='retrained'):
        setup(threads)
        if variant not in ['retrained','converted']:raise ValueError('Unknown model variant')
        freeze=HERE/'frozen_selection.json' if variant=='retrained' else HERE/'converted/frozen_selection.json'
        record = json.loads(freeze.read_text())['candidates'][0]
        self.run = Path(record['run_path'])
        assert sha(self.run/'best.pt') == record['checkpoint_sha256']
        assert sha(record['bias_file']) == record['bias_sha256']
        ck = torch.load(self.run/'best.pt', map_location='cpu', weights_only=True)
        self.model = Classifier(initial='scratch')
        self.model.load_state_dict(ck['state'], strict=True)
        self.model.to(device).eval(); self.device = device
        self.bias = json.loads(Path(record['bias_file']).read_text())
        self.classes = json.loads((DATA/'manifest.json').read_text())['classes']

    @torch.inference_mode()
    def predict(self, x, batch_size=1024):
        if batch_size <= 0:
            raise ValueError('batch_size must be positive')
        x = canonical(x)
        result = []
        for start in range(0, len(x), batch_size):
            part = x[start:start + batch_size]
            logits = self.model(torch.as_tensor(part, device=self.device)).cpu().numpy()
            result.append(decisions(logits, self.bias, part))
        return np.concatenate(result) if result else np.empty(0, dtype='i2')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('input'); p.add_argument('--output', required=True)
    p.add_argument('--device', default='cpu'); p.add_argument('--threads', type=int, default=4)
    p.add_argument('--variant',default='retrained',choices=['retrained','converted'])
    args = p.parse_args()
    x = np.load(args.input, allow_pickle=False, mmap_mode='r')
    np.save(args.output, Predictor(args.device, args.threads, args.variant).predict(x))
