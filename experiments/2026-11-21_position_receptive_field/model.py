"""Position-readout, receptive-field and depth variants of the public 30pktTCNET backbone.

Input x: [B, 3, 30] float, channels (ipt, direction, size). Time is zeroed (size+direction only).
"""
import sys
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F

BASE = Path(__file__).resolve().parents[1] / '2026-11-15_overnight53_local'
sys.path.insert(0, str(BASE))
from core import PUBLIC, StableGeM, C  # noqa: E402
from cesnet_models.models import model_30pktTCNET_256  # noqa: E402
from cesnet_models.architectures.multimodal_cesnet_enhanced import Bottleneck, PadConv1d  # noqa: E402

WIDTHS = [192, 256, 384, 448]
READOUTS = ['gem', 'seg3', 'seg6', 'flatten', 'attention', 'exchange', 'direction']


def parse(spec):
    """'readout=attention,pos=1,dil=1222,depth=5' -> dict with defaults."""
    cfg = dict(readout='gem', pos=0, dil='1111', depth=4, hidden=256, hlayers=1)
    for part in filter(None, spec.split(',')):
        k, v = part.split('=')
        cfg[k] = v if k in ('readout', 'dil') else int(v)
    assert cfg['readout'] in READOUTS and len(cfg['dil']) == 4 and 2 <= cfg['depth'] <= 6
    return cfg


def receptive_field(cfg):
    kernels = [7, 7, 5, 3] + [3] * max(0, cfg['depth'] - 4)
    dil = [int(c) for c in cfg['dil']] + [int(cfg['dil'][-1])] * max(0, cfg['depth'] - 4)
    return 1 + sum((k - 1) * d for k, d in list(zip(kernels, dil))[:cfg['depth']])


def masked_mean(seq, w):
    """seq [B,C,L], w [B,L] (0/1) -> [B,C]."""
    return (seq * w[:, None]).sum(-1) / w.sum(-1, keepdim=True).clamp(min=1)


class Net(nn.Module):
    def __init__(self, spec, seed=815):
        super().__init__()
        self.cfg = cfg = parse(spec)
        torch.manual_seed(seed + 10000)
        w = model_30pktTCNET_256(weights=None)
        state = torch.load(PUBLIC, map_location='cpu', weights_only=True)
        state.pop('arcface_module.W', None)
        w.load_state_dict(state, strict=True)
        bb = self.backbone = w.backbone_model
        bb.save_psizes_hist = False
        bb.mlp_shared = nn.Identity(); bb.use_mlp_shared = False
        bb.cnn_ppi_global_pool[0] = StableGeM(bb.cnn_ppi_global_pool[0])
        # receptive field: change dilation of the k>1 conv in each pretrained block (weights unchanged)
        for block, d in zip(list(bb.cnn_ppi), cfg['dil']):
            conv = block.conv2; k = conv.kernel_size[0]; d = int(d)
            conv.dilation = (d,); conv.padding = ((k - 1) // 2 * d,)
        torch.manual_seed(seed + 20000)
        blocks = list(bb.cnn_ppi)[:min(4, cfg['depth'])]
        for _ in range(cfg['depth'] - 4):  # extra blocks start as identity (norm3 gamma = 0)
            b = Bottleneck(448, 448, 3, conv=PadConv1d, norm=nn.BatchNorm1d, dropout_rate_path=0.3)
            d = int(cfg['dil'][-1]); b.conv2.dilation = (d,); b.conv2.padding = (d,)
            nn.init.zeros_(b.norm3.weight)
            blocks.append(b)
        bb.cnn_ppi = nn.Sequential(*blocks)
        ch = self.ch = WIDTHS[min(4, cfg['depth']) - 1]
        self.pos = nn.Parameter(torch.zeros(1, 32, 30)) if cfg['pos'] else None
        bb.cnn_ppi_stem = _Stem(self)
        bb.cnn_ppi.register_forward_hook(self._capture)
        r = cfg['readout']
        if r == 'flatten':
            self.reduce = nn.Linear(ch, 32); extra = 30 * 32
        elif r == 'attention':
            self.heads = 4; self.score = nn.Linear(ch, 4); self.pos_bias = nn.Parameter(torch.zeros(30, 4)); extra = 4 * ch
        elif r == 'direction':
            self.reduce = nn.Linear(ch, 32); extra = 2 * 12 * 32 + 2
        elif r in ('seg3', 'exchange'):
            extra = 3 * ch
        elif r == 'seg6':
            extra = 6 * ch
        else:
            extra = 0
        dim = ch + extra
        layers = [nn.LayerNorm(dim), nn.Linear(dim, cfg['hidden']), nn.GELU(), nn.Dropout(.1)]
        for _ in range(cfg['hlayers'] - 1):
            layers += [nn.Linear(cfg['hidden'], cfg['hidden']), nn.GELU(), nn.Dropout(.1)]
        self.head = nn.Sequential(*layers, nn.Linear(cfg['hidden'], C))
        self.last_attention = None

    def _capture(self, module, inputs, out):
        self.sequence = out

    def features(self, x):
        x = x.clone(); x[:, 0] = 0  # size + direction only
        direction = x[:, 1]
        self.valid = (direction != 0).float()
        z = self.backbone.forward_features(x, None)  # GeM over all 30 positions (as in the production model)
        seq = self.sequence  # [B, ch, 30]
        r = self.cfg['readout']; v = self.valid
        if r == 'gem':
            return z
        if r in ('seg3', 'seg6'):
            k = 3 if r == 'seg3' else 6
            return torch.cat([z, F.adaptive_avg_pool1d(seq, k).flatten(1)], 1)
        if r == 'flatten':
            red = self.reduce(seq.transpose(1, 2)) * v[..., None]  # [B,30,32]
            return torch.cat([z, red.flatten(1)], 1)
        if r == 'attention':
            s = self.score(seq.transpose(1, 2)) + self.pos_bias  # [B,30,H]
            s = s.masked_fill(v[..., None] == 0, -1e4)
            a = s.softmax(1)
            self.last_attention = a.detach()
            pooled = torch.einsum('bcl,blh->bhc', seq, a)  # [B,H,ch]
            return torch.cat([z, pooled.flatten(1)], 1)
        if r == 'exchange':
            server = (direction < 0).float(); pos = torch.arange(30, device=x.device)[None].float()
            has_server = server.sum(1, keepdim=True) > 0
            first = torch.where(has_server, (server * 1e3 + (29 - pos)).argmax(1, keepdim=True).float(), torch.full_like(server[:, :1], 30.))
            # end of first consecutive server burst: first non-server position after `first`
            after = (pos > first) & (server == 0)
            burst_end = torch.where(after.any(1, keepdim=True), (after.float() * 1e3 + (29 - pos)).argmax(1, keepdim=True).float(), torch.full_like(first, 30.))
            seg_a = (pos < first).float() * v
            seg_b = ((pos >= first) & (pos < burst_end)).float() * v
            seg_c = (pos >= burst_end).float() * v
            return torch.cat([z, masked_mean(seq, seg_a), masked_mean(seq, seg_b), masked_mean(seq, seg_c)], 1)
        if r == 'direction':
            red = self.reduce(seq.transpose(1, 2))  # [B,30,32]
            parts = []
            for dmask in ((direction > 0).float(), (direction < 0).float()):
                rank = dmask.cumsum(1) - 1; count = dmask.sum(1, keepdim=True)
                first = torch.stack([(rank == j).float() * dmask for j in range(8)], 1)  # [B,8,30]
                last = torch.stack([(rank == count - 4 + j).float() * dmask for j in range(4)], 1)  # [B,4,30]
                sel = torch.cat([first, last], 1)
                parts.append(torch.einsum('bsl,blc->bsc', sel, red).flatten(1))
                parts.append((count > 0).float())
            return torch.cat([z] + parts, 1)
        raise ValueError(r)

    def forward(self, x):
        return self.head(self.features(x))


class _Stem(nn.Module):
    """Replaces the identity stem: adds an optional learned position embedding to valid positions."""
    def __init__(self, owner):
        super().__init__(); self.__dict__['owner'] = owner  # avoid registering parent as submodule

    def forward(self, e):
        o = self.owner
        if o.pos is None:
            return e
        return e + o.pos * o.valid[:, None]
