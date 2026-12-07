"""Controlled student follow-ups on the existing canonical [IPT, DIR, SIZE] PPI.

Only the first 30 stored packets are available. Window/sampling interventions
cannot use later packets. Training augmentations are inactive in eval mode.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F


VARIANTS = [
    'baseline', 'embedding', 'hybrid', 'embedding_jitter', 'hybrid_jitter',
    'hybrid_jitter_long150', 'hybrid_jitter_rf19', 'hybrid_jitter_rf19_long150',
    'no_size', 'size_dropout', 'wide2', 'wide4', 'batch64', 'batch256',
    'batch64_updates', 'batch256_updates', 'mask_first8', 'prefix15', 'prefix20',
    'window20', 'sample_uniform15', 'sample_random15', 'hybrid_logitKD',
    'hybrid_pooledKD', 'hybrid_hierKD', 'prefix_fullstats',
]

JITTER_VARIANTS = {
    'embedding_jitter', 'hybrid_jitter', 'hybrid_jitter_long150',
    'hybrid_jitter_rf19', 'hybrid_jitter_rf19_long150',
}
PROJECTION_VARIANTS = {'hybrid_pooledKD', 'hybrid_hierKD'}


def _rand(shape, ppi, generator):
    """Allow a supplied CPU generator as well as a device-local generator."""
    device = ppi.device if generator is None else generator.device
    return torch.rand(shape, device=device, generator=generator).to(ppi.device)


def _randint(low, high, shape, ppi, generator):
    device = ppi.device if generator is None else generator.device
    return torch.randint(low, high, shape, device=device, generator=generator).to(ppi.device)


def _compress_selection(ppi, indices, selected_valid):
    """Retain ordered selected packets and reconstruct elapsed IPT between them.

    IPT is the sum of the stored intervals, then clipped to the existing
    65,000 ms contract. It cannot recover intervals clipped before storage.
    The first retained packet has IPT 0; remaining output slots are padding.
    """
    k = indices.shape[1]
    selected = ppi.gather(2, indices[:, None].expand(-1, 3, -1)).clone()
    elapsed = ppi[:, 0].cumsum(-1).gather(1, indices)
    selected[:, 0, 0] = 0
    selected[:, 0, 1:] = (elapsed[:, 1:] - elapsed[:, :-1]).clamp(0, 65000)
    selected = selected * selected_valid[:, None]
    return F.pad(selected, (0, ppi.shape[-1] - k))


def transform_input(ppi, variant, training, generator=None):
    """Apply one predeclared input intervention without mutating caller data.

    SIZE jitter: independent integer U[-16,16] at each valid packet during
    training, clipped to [1,1500]. SIZE dropout: probability .5 per entire flow.
    The original DIR-derived validity mask is preserved for these two changes.

    Window: a contiguous window of min(20,L) valid packets, uniformly sampled
    start during training; deterministic first20 at evaluation. Sampling:
    min(15,L) valid packets, ordered; uniform linspace with rounded positions,
    or random without replacement in training and uniform at evaluation.
    """
    if variant not in VARIANTS:
        raise ValueError(f'Unknown variant: {variant}')
    if ppi.ndim != 3 or ppi.shape[1:] != (3, 30):
        raise ValueError('Expected canonical PPI with shape [N,3,30]')
    mask = ppi[:, 1] != 0
    if variant in JITTER_VARIANTS and training:
        out = ppi.clone()
        noise = _randint(-16, 17, ppi[:, 2].shape, ppi, generator)
        out[:, 2] = torch.where(mask, (ppi[:, 2] + noise).clamp(1, 1500), ppi[:, 2])
        return out
    if variant == 'no_size' or (variant == 'size_dropout' and training):
        out = ppi.clone()
        if variant == 'no_size':
            out[:, 2] = 0
        else:
            drop = _rand((len(ppi), 1), ppi, generator) < .5
            out[:, 2] = torch.where(drop & mask, 0, ppi[:, 2])
        return out
    if variant in {'mask_first8', 'prefix15', 'prefix20'}:
        out = ppi.clone()
        if variant == 'mask_first8':
            # Position-preserving prefix masking, not protocol-aware handshake detection.
            out[:, :, :8] = 0
        else:
            out[:, :, (15 if variant == 'prefix15' else 20):] = 0
        return out
    if variant not in {'window20', 'sample_uniform15', 'sample_random15'}:
        return ppi

    length = mask.sum(-1)
    positions = torch.arange(30, device=ppi.device).expand(len(ppi), -1)
    # Also behaves correctly with holes in the validity mask.
    valid_positions = torch.where(mask, positions, 30).sort(-1).values
    if variant == 'window20':
        k = 20
        count = length.clamp_max(k)
        starts = torch.zeros_like(length)
        if training:
            starts = (_rand((len(ppi),), ppi, generator) * (length-count+1)).long()
        ranks = starts[:, None] + torch.arange(k, device=ppi.device)[None]
        indices = valid_positions.gather(1, ranks.clamp_max(29)).clamp_max(29)
    else:
        k = 15
        count = length.clamp_max(k)
        if variant == 'sample_random15' and training:
            priorities = _rand(mask.shape, ppi, generator)
            priorities = torch.where(mask, priorities, 2.)
            candidates = priorities.argsort(-1)[:, :k]
            candidate_valid = mask.gather(1, candidates)
            indices = torch.where(candidate_valid, candidates, 30).sort(-1).values.clamp_max(29)
        else:
            ranks = (torch.arange(k, device=ppi.device)[None] *
                     (length-1).clamp_min(0)[:, None] /
                     (count-1).clamp_min(1)[:, None]).round().long().clamp_max(29)
            indices = valid_positions.gather(1, ranks).clamp_max(29)
    selected_valid = torch.arange(k, device=ppi.device)[None] < count[:, None]
    return _compress_selection(ppi, indices, selected_valid)


def _attention(x):
    # ReLU activations have already been masked at invalid packet positions.
    return F.normalize(x.square().mean(1), p=2, dim=-1, eps=1e-12)


class Student(nn.Module):
    def __init__(self, classes, variant='baseline'):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(f'Unknown variant: {variant}')
        self.variant = variant
        # Exact old construction order: baseline and embedding weights match.
        self.blocks = nn.ModuleList([
            nn.Conv1d(3, 32, 3, padding=1),
            nn.Conv1d(32, 64, 3, padding=1),
            nn.Conv1d(64, 64, 3, padding=1),
        ])
        self.head = nn.Linear(64, classes)
        self.output_channels = 64
        self.uses_embedding = variant.startswith('embedding') or variant.startswith('hybrid')
        self.is_hybrid = variant.startswith('hybrid')
        if self.uses_embedding:
            self.size_embedding = nn.Embedding(1501, 8, padding_idx=0)
            self.blocks[0] = nn.Conv1d(11 if self.is_hybrid else 10, 32, 3, padding=1)
        if variant in {'wide2', 'wide4'}:
            scale = 2 if variant == 'wide2' else 4
            a, b, c = 32*scale, 64*scale, 64*scale
            self.blocks = nn.ModuleList([
                nn.Conv1d(3, a, 3, padding=1),
                nn.Conv1d(a, b, 3, padding=1),
                nn.Conv1d(b, c, 3, padding=1),
            ])
            self.head = nn.Linear(c, classes)
            self.output_channels = c
        if '_rf19' in variant:
            for block, dilation in zip(self.blocks, [1, 3, 5]):
                block.dilation = (dilation,)
                block.padding = (dilation,)
        if variant == 'prefix_fullstats':
            self.summary = nn.Sequential(nn.Linear(37, 16), nn.ReLU())
            self.head = nn.Linear(80, classes)
            self.output_channels = 80
        # Construct after the complete inference model, preserving core KD init.
        # This adapter is used only for auxiliary distillation losses.
        if variant in PROJECTION_VARIANTS:
            self.projection = nn.Linear(self.output_channels, 448, bias=False)

    def forward(self, ppi, stats=None, return_features=False):
        ppi = transform_input(ppi, self.variant, self.training)
        mask = ppi[:, 1:2] != 0
        x = torch.stack([
            torch.log1p(ppi[:, 0])/math.log1p(65000),
            ppi[:, 1], ppi[:, 2]/1500,
        ], dim=1)
        if self.uses_embedding:
            size = torch.where(mask[:, 0], ppi[:, 2], 0).long()
            embedded = self.size_embedding(size).transpose(1, 2)
            x = torch.cat([x if self.is_hybrid else x[:, :2], embedded], dim=1)
        first = None
        for i, block in enumerate(self.blocks):
            x = F.relu(block(x))*mask
            if i == 0 and return_features:
                first = _attention(x)
        pooled = x.sum(-1)/mask.sum(-1).clamp_min(1)
        if self.variant == 'prefix_fullstats':
            if stats is None or stats.shape != (len(ppi), 37):
                raise ValueError('prefix_fullstats requires train-standardized [N,37] summaries')
            pooled = torch.cat([pooled, self.summary(stats)], dim=1)
        logits = self.head(pooled)
        if not return_features:
            return logits
        features = {
            'pooled': pooled,
            'attentions': torch.stack([first, _attention(x)], dim=1),
            'mask': mask[:, 0],
        }
        if self.variant in PROJECTION_VARIANTS:
            features['projected'] = self.projection(pooled)
        return logits, features


def make_model(classes, variant, seed):
    torch.manual_seed(seed+10000)
    return Student(classes, variant)
