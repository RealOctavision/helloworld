"""Matched scratch teachers: original refined backbone and twice its CNN width.

Inputs are the current 30-packet PPI contract (IPT ms, direction, packet size).
Apply prepare_inputs once when preparing arrays; forward expects clipped PPI.
No public weights, observation-time crop, or fitted input scaler is used here.
"""
import math

import numpy as np
import torch
from torch import nn
from cesnet_models.architectures.multimodal_cesnet_enhanced import (
    AdaptiveGeM, Multimodal_CESNET_Enhanced,
)
from cesnet_models.models import Model_30pktTCNET_256_Weights

GEM_MODE = 'global_logmeanexp_fp64_v1'
CHANNELS = {'base': (192, 256, 384, 448), 'wide': (384, 512, 768, 896)}


class StableGeM(AdaptiveGeM):
    """Same learned GeM, evaluated in log space as in the stable prior runs."""

    def forward(self, x):
        if self.output_size != 1 or x.shape[-1] == 0:
            raise ValueError('StableGeM requires nonempty global pooling')
        # Keep FP64 GeM on CPU; transfers retain autograd for features and p.
        work = x.cpu() if x.device.type == 'mps' else x
        exponent = self.p.cpu() if x.device.type == 'mps' and isinstance(self.p, torch.Tensor) else self.p
        p = torch.as_tensor(exponent, dtype=torch.float64, device=work.device)
        if not bool(torch.isfinite(p).all()) or not bool((p != 0).all()):
            raise ValueError('Invalid GeM exponent')
        logs = work.double().clamp(min=self.eps).log()
        return ((torch.logsumexp(p * logs, dim=-1, keepdim=True)
                 - math.log(x.shape[-1])) / p).exp().to(x.dtype).to(x.device)


def prepare_inputs(raw):
    """Official clipping only; retain the current full 30-packet observation."""
    raw = np.asarray(raw)
    if raw.ndim != 3 or raw.shape[1:] != (3, 30):
        raise ValueError('Expected PPI shape (N, 3, 30)')
    transform = Model_30pktTCNET_256_Weights.DEFAULT.transforms['ppi_transform']
    return np.ascontiguousarray(transform(raw.copy()), dtype=np.float32)


class Teacher(nn.Module):
    def __init__(self, size='base', num_classes=20):
        super().__init__()
        if size not in CHANNELS:
            raise ValueError(f'size must be one of {tuple(CHANNELS)}')
        if not isinstance(num_classes, int) or num_classes < 1:
            raise ValueError('num_classes must be a positive integer')
        self.size = size
        self.num_classes = num_classes
        self.num_features = CHANNELS[size][-1]
        # Explicitly match model_30pktTCNET_256's backbone configuration.
        # Only CNN widths and the refined feature width differ between sizes.
        self.backbone = Multimodal_CESNET_Enhanced(
            num_classes=0, use_mlp_flowstats=False, init_weights=True,
            cnn_ppi_stem_type='embed', pe_size_embedding=20,
            pe_size_include_dir=False, pe_size_init='ple', pe_size_ple_bin_size=100,
            pe_ipt_processing='embed', pe_ipt_embedding=10, pe_onehot_dirs=True,
            conv_normalization='batch-norm', linear_normalization='batch-norm',
            cnn_ppi_channels=CHANNELS[size], cnn_ppi_strides=(1, 1, 1, 1),
            cnn_ppi_kernel_sizes=(7, 7, 5, 3), cnn_ppi_use_stdconv=False,
            cnn_ppi_downsample_avg=True, cnn_ppi_blocks_dropout=0.3,
            cnn_ppi_first_bottle_ratio=0.25, cnn_ppi_global_pool='gem-3-learnable',
            cnn_ppi_global_pool_act=False, cnn_ppi_global_pool_dropout=0.0,
            use_mlp_shared=True, mlp_shared_size=self.num_features,
            mlp_shared_dropout=0.0, save_psizes_hist=True,
        )
        # Keep the original state layout, while disabling unused histogram writes.
        self.backbone.save_psizes_hist = False
        self.backbone.cnn_ppi_global_pool[0] = StableGeM(1, p=3., learnable_p=True)
        self.register_buffer('_stable_gem_version', torch.tensor(1, dtype=torch.uint8))
        self.backbone.classifier = nn.Linear(self.num_features, num_classes)
        self.backbone.num_classes = num_classes

    def reset_classifier(self, num_classes, seed=42):
        """Replace the task head after pretraining; create a new optimizer after this."""
        if not isinstance(num_classes, int) or num_classes < 1:
            raise ValueError('num_classes must be a positive integer')
        previous = self.backbone.classifier.weight
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            classifier = nn.Linear(self.num_features, num_classes)
        self.backbone.classifier = classifier.to(device=previous.device, dtype=previous.dtype)
        self.backbone.classifier.train(self.training)
        self.num_classes = self.backbone.num_classes = num_classes
        return self

    def forward_features(self, ppi):
        return self.backbone.forward_features(ppi, None)

    def forward(self, ppi):
        return self.backbone.forward_head(self.forward_features(ppi))


def build_teacher(size='base', num_classes=20, seed=42):
    """Deterministic CPU construction; both capacities start without trained weights."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return Teacher(size=size, num_classes=num_classes)


def extract_features(model, ppi):
    return model.forward_features(ppi)
