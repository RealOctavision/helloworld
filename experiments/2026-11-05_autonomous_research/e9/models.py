"""Exact Q1 hybrid student and numerically stable frozen teacher.

Augmentation is applied once by the runner, so CE/KD observe paired views.
This module never downloads weights or starts training.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F


class Student(nn.Module):
    def __init__(self, classes):
        super().__init__()
        # Preserve the preceding experiment's constructor/RNG order and keys.
        self.blocks = nn.ModuleList([nn.Conv1d(3, 32, 3, padding=1),
                                     nn.Conv1d(32, 64, 3, padding=1),
                                     nn.Conv1d(64, 64, 3, padding=1)])
        self.head = nn.Linear(64, classes)
        self.size_embedding = nn.Embedding(1501, 8, padding_idx=0)
        self.blocks[0] = nn.Conv1d(11, 32, 3, padding=1)

    def forward(self, ppi):
        mask = ppi[:, 1:2] != 0
        continuous = torch.stack([torch.log1p(ppi[:, 0])/math.log1p(65000),
                                  ppi[:, 1], ppi[:, 2]/1500], dim=1)
        sizes = torch.where(mask[:, 0], ppi[:, 2], 0).long()
        x = torch.cat([continuous, self.size_embedding(sizes).transpose(1, 2)], dim=1)
        for block in self.blocks:
            x = F.relu(block(x))*mask
        return self.head(x.sum(-1)/mask.sum(-1).clamp_min(1))


class StableAdaptiveGeM(nn.Module):
    def __init__(self, original):
        super().__init__()
        if original.output_size != 1:
            raise ValueError('Only the existing global pooling is supported')
        self.p, self.eps, self.output_size = original.p, original.eps, original.output_size

    def forward(self, x):
        log_power = x.clamp(min=self.eps).log()*self.p
        log_mean = torch.logsumexp(log_power, dim=-1, keepdim=True)-math.log(x.shape[-1])
        return (log_mean/self.p).exp()


class Teacher(nn.Module):
    def __init__(self, classes, pretrained_path=None):
        super().__init__()
        from cesnet_models.models import model_30pktTCNET_256
        wrapper = model_30pktTCNET_256(weights=None)
        if pretrained_path is not None:
            state = torch.load(pretrained_path, map_location='cpu', weights_only=True)
            state.pop('arcface_module.W', None)
            wrapper.load_state_dict(state, strict=True)
        self.backbone = wrapper.backbone_model
        self.backbone.cnn_ppi_global_pool[0] = StableAdaptiveGeM(self.backbone.cnn_ppi_global_pool[0])
        self.backbone.save_psizes_hist = False
        self.backbone.mlp_shared = nn.Identity()
        self.backbone.use_mlp_shared = False
        self.head = nn.Linear(448, classes)

    def train(self, mode=True):
        super().train(mode)
        for module in self.backbone.modules():
            if isinstance(module, nn.modules.batchnorm._BatchNorm):
                module.eval()
        return self

    def forward(self, ppi):
        return self.head(self.backbone.forward_features(ppi, None))


def make_student(classes, seed):
    torch.manual_seed(int(seed)+10000)
    model = Student(classes)
    if sum(p.numel() for p in model.parameters()) != 31656+65*classes:
        raise AssertionError('Hybrid architecture parameter count changed')
    return model


def augment(ppi, generator):
    """One integer U[-16,16] size perturbation per valid packet."""
    out = ppi.clone()
    mask = ppi[:, 1] != 0
    noise = torch.randint(-16, 17, ppi[:, 2].shape,
                          generator=generator, device=generator.device).to(ppi.device)
    out[:, 2] = torch.where(mask, (ppi[:, 2]+noise).clamp(1, 1500), ppi[:, 2])
    return out


def objective(logits, y, weights, *, teacher_logits=None, alpha=.5,
              temperature=1., label_smoothing=0.):
    if not 0 <= alpha <= 1 or temperature <= 0 or not 0 <= label_smoothing < 1:
        raise ValueError('Invalid loss settings')
    sample_weights = weights[y]
    denominator = sample_weights.sum()
    ce = (F.cross_entropy(logits, y, reduction='none',
                          label_smoothing=label_smoothing)*sample_weights).sum()/denominator
    if teacher_logits is None or alpha == 0:
        return ce, {'ce': ce, 'total': ce}
    kl = F.kl_div(F.log_softmax(logits/temperature, dim=1),
                  F.softmax(teacher_logits.detach()/temperature, dim=1),
                  reduction='none').sum(1)
    kl = (kl*sample_weights).sum()/denominator*temperature**2
    loss = (1-alpha)*ce+alpha*kl
    return loss, {'ce': ce, 'kl_t2': kl, 'total': loss}


def make_teacher(classes, seed, pretrained_path):
    torch.manual_seed(int(seed)+10000)
    model = Teacher(classes, pretrained_path)
    torch.manual_seed(int(seed)+20000)
    model.head.reset_parameters()
    if sum(p.numel() for p in model.parameters()) != 686613+449*classes:
        raise AssertionError('Teacher architecture changed')
    return model
