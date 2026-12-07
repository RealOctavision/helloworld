"""Matched Q1 teacher/student models; shared augmentation is explicit in training."""
import hashlib
import math
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from cesnet_models.models import model_30pktTCNET_256
from student_base import Student, transform_input

VARIANTS = ('teacher', 'student_ce', 'student_kd')


class StableAdaptiveGeM(nn.Module):
    """The same learned generalized mean without tiny FP32 intermediate powers."""
    def __init__(self, original):
        super().__init__()
        if original.output_size != 1:
            raise ValueError('This numerical repair is scoped to the teacher global pool')
        # Preserve the existing parameter, checkpoint key, epsilon and shape.
        self.p = original.p
        self.eps = original.eps
        self.output_size = original.output_size

    def forward(self, x):
        # exp(log(mean(exp(p * log(max(x, eps))))) / p), in log space.
        # The original power/average/root sequence can underflow before its root.
        log_power = x.clamp(min=self.eps).log() * self.p
        log_mean = torch.logsumexp(log_power, dim=-1, keepdim=True) - math.log(x.shape[-1])
        return (log_mean / self.p).exp()


class Teacher(nn.Module):
    def __init__(self, classes, pretrained_path=None):
        super().__init__()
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
        self.freeze_bn_statistics = True

    def train(self, mode=True):
        super().train(mode)
        if mode:
            for module in self.backbone.modules():
                if isinstance(module, nn.modules.batchnorm._BatchNorm):
                    module.eval()
        return self

    def forward(self, ppi, stats=None):
        if stats is not None:
            raise ValueError('Teacher observes PPI only')
        return self.head(self.backbone.forward_features(ppi, None))


def make_model(classes, variant, seed, pretrained_path=None):
    if variant not in VARIANTS:
        raise ValueError(variant)
    torch.manual_seed(int(seed) + 10000)
    if variant == 'teacher':
        model = Teacher(classes, pretrained_path)
        torch.manual_seed(int(seed) + 20000)
        model.head.reset_parameters()
        expected = 686613 + 449 * classes
    else:
        # Same inference architecture/state keys as legacy hybrid+jitter;
        # the hybrid variant does not apply another internal augmentation.
        model = Student(classes, 'hybrid')
        expected = 31656 + 65 * classes
    assert sum(p.numel() for p in model.parameters()) == expected
    return model


def augment(ppi, generator):
    return transform_input(ppi, 'hybrid_jitter', True, generator=generator)


def weighted_loss(logits, y, weights, teacher_logits=None, alpha=.5, temperature=1.):
    if not 0 <= alpha <= 1 or temperature <= 0:
        raise ValueError('Invalid distillation strength/temperature')
    sample_weights = weights[y]
    ce = (F.cross_entropy(logits, y, reduction='none') * sample_weights).sum() / sample_weights.sum()
    if teacher_logits is None or alpha == 0:
        return ce
    kl = F.kl_div(F.log_softmax(logits / temperature, dim=1),
                  F.softmax(teacher_logits.detach() / temperature, dim=1), reduction='none').sum(1)
    kl = (kl * sample_weights).sum() / sample_weights.sum()
    return (1-alpha)*ce + alpha*temperature*temperature*kl
