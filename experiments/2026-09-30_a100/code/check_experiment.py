"""One runnable check for sampling and feature removal; no network or training."""
import numpy as np
import torch
from runner import FeatureStudent, nested_indices, statistics

y = np.repeat(np.arange(3), 12)
a = nested_indices(y, 8, 42)
b = nested_indices(y, 4, 42)
assert set(b) <= set(a) and len(set(a)) == 24
assert np.array_equal(np.bincount(y[a]), [8, 8, 8])
x = torch.zeros(2, 3, 30)
x[:, :, :3] = torch.tensor([[0, 100, 200], [1, -1, 1], [1200, 90, 200]])
model = FeatureStudent(3, drop=1)
model.eval()
changed = x.clone()
changed[:, 1, :3] *= -1
with torch.no_grad():
    assert torch.equal(model(x), model(changed)), 'Dropped directions still affect logits'
    assert not torch.equal(model(x), model(torch.zeros_like(x))), 'Direction removal erased the valid mask'
    assert torch.isfinite(model(x)).all()
features, names = statistics(x.numpy())
assert features.shape == (2, len(names)) and np.isfinite(features).all()
assert features[0, names.index('packet_count')] == 3
print('PASS: nested balanced sampling, feature removal preserves packets, finite statistics')
