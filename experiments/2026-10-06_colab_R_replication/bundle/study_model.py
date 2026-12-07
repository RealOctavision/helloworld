import torch
from torch import nn
from torch.nn import functional as F

def fixed_ipt_bins():
    bins = torch.cat([torch.tensor([0]), torch.arange(1, 11), torch.arange(12, 32, 2), torch.arange(33, 63, 3), torch.arange(65, 205, 5), torch.arange(210, 510, 10), torch.arange(525, 1025, 25), torch.arange(1050, 2050, 50), torch.arange(2100, 5100, 100), torch.arange(5250, 7750, 250), torch.arange(8000, 15500, 500), torch.arange(16000, 32000, 1000)])
    bins[-1] = 2 ** 32
    return bins

class CompactClassifier(nn.Module):

    def __init__(self, classes, pretrained=False):
        super().__init__()
        self.size_embedding = nn.Embedding(1501, 20, padding_idx=0)
        self.ipt_embedding = nn.Embedding(200, 10, padding_idx=0)
        self.blocks = nn.ModuleList([nn.Conv1d(a, b, k, padding=k // 2) for a, b, k in [(32, 32, 5), (32, 64, 3), (64, 64, 3)]])
        self.head = nn.Linear(64, classes)
        self.register_buffer('ipt_bins', fixed_ipt_bins())
        assert not pretrained, 'Load the exported initial state explicitly'

    def forward(self, x, return_features=False):
        size = self.size_embedding(x[:, 2].long())
        ipt = self.ipt_embedding(torch.bucketize(x[:, 0].contiguous(), self.ipt_bins))
        direction = torch.stack([(x[:, 1] > 0).to(x.dtype), (x[:, 1] < 0).to(x.dtype)], dim=-1)
        h = torch.cat([ipt, direction, size], dim=-1).transpose(1, 2)
        mask = (x[:, 1:2] != 0).to(x.dtype)
        for block in self.blocks:
            h = F.relu(block(h)) * mask
        f = h.sum(-1) / mask.sum(-1).clamp_min(1)
        z = self.head(f)
        return (z, f) if return_features else z

def objective(z, truth, target, manual, arm, tau=2.0, alpha=0.5):
    if arm in ['C', 'S', 'L', 'P', 'teacher']:
        return F.cross_entropy(z, truth)
    pseudo = target.detach().argmax(1)
    hard = torch.where(manual, truth, pseudo)
    ce_hard = F.cross_entropy(z, hard, reduction='none')
    if arm == 'A':
        return ce_hard.mean()
    soft = tau ** 2 * F.kl_div(F.log_softmax(z / tau, dim=1), F.softmax(target.detach() / tau, dim=1), reduction='none').sum(1)
    if arm == 'B':
        return (0.5 * ce_hard + 0.5 * soft).mean()
    ce_truth = F.cross_entropy(z, truth, reduction='none')
    if arm in ['D', 'R']:
        return ((1.0 - alpha) * ce_truth + alpha * soft).mean()
    if arm == 'E':
        return (0.25 * ce_truth + 0.25 * ce_hard + 0.5 * soft).mean()
    raise ValueError('Unknown arm ' + arm)
