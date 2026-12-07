"""Per-datagram QUIC type embedding added to the unchanged M2 packet embedding."""
import numpy as np
import torch
from torch import nn
from base_model import Teacher as BaseTeacher

TYPE_NAMES = ['initial', 'zero_rtt', 'handshake', 'retry', 'version_negotiation',
              'fixed_bit', 'no_recorded_bits']


def type_features(x, qp, arm, seed, split):
    """Shuffle complete bit vectors within each flow, never the PPI or padding."""
    valid = x[:, 1] != 0
    q = qp.copy()
    if arm == 'shuffled':
        # Independent reproducible permutations in train, validation, and test.
        rng = np.random.default_rng(np.random.SeedSequence([seed, split, 161114]))
        random_order = np.argsort(np.where(valid, rng.random(q.shape), 2.), axis=1,
                                  kind='stable')
        # Canonical data have a valid prefix. Assert rather than silently moving padding.
        assert np.array_equal(valid, np.arange(30)[None, :] < valid.sum(1)[:, None])
        q = np.take_along_axis(q, random_order, axis=1)
        assert np.array_equal(np.sort(np.where(valid, q, 0), axis=1),
                              np.sort(np.where(valid, qp, 0), axis=1))
    elif arm not in ('raw', 'typed'):
        raise ValueError(arm)
    bits = np.array([1, 2, 4, 8, 16, 128], dtype=np.uint8)
    t = np.concatenate([((q[:, None, :] & bits[None, :, None]) != 0),
                        (q == 0)[:, None, :]], axis=1).astype(np.float32)
    t *= valid[:, None, :]
    if arm == 'raw':
        t[:] = 0
    return t


class Teacher(BaseTeacher):
    def __init__(self, checkpoint, seed):
        super().__init__(checkpoint, seed)
        b = self.backbone
        assert str(b.cnn_ppi_stem_type) == 'embed'
        assert str(b.pe_ipt_processing) == 'embed'
        assert not b.pe_size_include_dir and b.pe_onehot_dirs
        assert isinstance(b.cnn_ppi_stem, nn.Identity)
        assert not b.use_mlp_flowstats and not b.use_mlp_shared
        # 7 x 32 = 224 weights. Zero initialization preserves the pretrained function.
        self.type_embedding = nn.Conv1d(7, 32, kernel_size=1, bias=False)
        nn.init.zeros_(self.type_embedding.weight)

    def forward(self, x, types):
        b = self.backbone
        sizes = b.packet_size_nn_embedding(x[:, 2].int())
        ipts = b.packet_ipt_nn_embedding(torch.bucketize(x[:, 0].contiguous(), b.ipt_bins))
        directions = ((x[:, 1] > 0).int().unsqueeze(-1),
                      (x[:, 1] < 0).int().unsqueeze(-1))
        embedded = torch.cat((ipts,) + directions + (sizes,), dim=2).transpose(1, 2)
        embedded = embedded + self.type_embedding(types)
        return self.head(b.cnn_ppi_global_pool(b.cnn_ppi(b.cnn_ppi_stem(embedded))))
