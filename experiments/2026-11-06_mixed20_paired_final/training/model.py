"""Mixed20 packet-size CNN with matched pooling/readout parameter counts."""
import hashlib
import json
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


def readout(features, mask, mode):
    """Pool [batch,30,channels] after the shared mask-aware encoder."""
    count = mask.sum(1)
    # Encoder zeros every padded position after each convolution.
    mean = features.sum(1) / count.clamp_min(1)
    if mode == "A":
        parts = mean.unsqueeze(1).expand(-1, 3, -1)
    else:
        regions = features.reshape(len(features), 3, 10, features.shape[-1])
        counts = mask.reshape(len(mask), 3, 10, 1).sum(2)
        if mode == "B":
            parts = regions.sum(2) / counts.clamp_min(1)
        else:
            parts = mean.unsqueeze(1) * (counts > 0)
    return torch.cat((mean, parts.flatten(1)), dim=1)


class PositionStudent(nn.Module):
    def __init__(self, mode):
        super().__init__()
        if mode not in ("A", "B", "C"):
            raise ValueError(mode)
        self.mode = mode
        self.size_embedding = nn.Embedding(1501, 8, padding_idx=0)
        self.blocks = nn.ModuleList([
            nn.Conv1d(10, 32, 3, padding=1),
            nn.Conv1d(32, 64, 3, padding=1),
            nn.Conv1d(64, 64, 3, padding=1),
        ])
        self.head = nn.Sequential(nn.Linear(256, 64), nn.ReLU(), nn.Linear(64, 20))

    def forward(self, ppi):
        direction = ppi[:, 1]
        mask = (direction != 0).unsqueeze(-1)
        sizes = torch.where(mask[..., 0], ppi[:, 2], 0).long()
        interval = torch.log1p(ppi[:, 0]) / math.log1p(65000)
        features = torch.cat((interval.unsqueeze(-1), direction.unsqueeze(-1),
                              self.size_embedding(sizes)), dim=-1)
        # A zero-padded stride-one cross-correlation expressed as one GEMM.
        # This avoids the slow CPU Conv1d batch path on local Apple silicon.
        for block in self.blocks:
            padded = F.pad(features, (0, 0, 1, 1))
            window = torch.cat((padded[:, :-2], padded[:, 1:-1], padded[:, 2:]), dim=-1)
            weight = block.weight.transpose(1, 2).reshape(block.out_channels, -1)
            features = F.relu(F.linear(window, weight, block.bias)) * mask
        return self.head(readout(features, mask, self.mode))


def load_run(path):
    """Load a completed validation-selected run; ready for raw canonical PPI."""
    path = Path(path)
    metadata = json.loads((path / "metrics.json").read_text())
    best = path / "best.pt"
    if hashlib.sha256(best.read_bytes()).hexdigest() != metadata["best_sha256"]:
        raise ValueError(f"Checkpoint digest mismatch: {path}")
    saved = torch.load(best, map_location="cpu", weights_only=True)
    model = PositionStudent(saved["mode"])
    model.load_state_dict(saved["model"])
    return model.eval()
