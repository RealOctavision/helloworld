"""Offline loading/input smoke check, not a trained classifier or accuracy test.

Usage: .venv/bin/python checks/check_teacher.py [--ppi raw_ppi.npy]
"""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path

import numpy as np
import torch
from cesnet_models.models import Model_30pktTCNET_256_Weights, model_30pktTCNET_256

ROOT = Path(__file__).resolve().parents[1]


def observation_window(raw):
    x = np.array(raw, dtype=np.float32, copy=True)
    if x.ndim != 3 or x.shape[1:] != (3, 30):
        raise ValueError("Expected unscaled PPI (B,3,30): IPT_ms, direction, UDP_payload_size")
    if not np.isfinite(x).all() or not np.isin(x[:, 1], [-1, 0, 1]).all():
        raise ValueError("Non-finite values or invalid direction")
    valid = x[:, 1] != 0
    if (x[:, 0] < 0).any() or not (x[:, 0, 0] == 0).all():
        raise ValueError("IPT must be nonnegative and first IPT zero")
    if not valid.any(axis=1).all() or (x[:, 2][valid] <= 0).any():
        raise ValueError("Empty flow or nonpositive payload size")
    if (valid[:, 1:] & ~valid[:, :-1]).any() or (x.transpose(0, 2, 1)[~valid] != 0).any():
        raise ValueError("Padding must be trailing and zero in all channels")
    keep = valid & (np.cumsum(x[:, 0], axis=1, dtype=np.float64) <= 1000)
    x *= keep[:, None, :]
    return x


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ppi", type=Path)
    args = parser.parse_args()
    # Boundary and zero-IPT regression in one small runnable check.
    example = np.zeros((1, 3, 30), dtype=np.float32)
    example[0, :, :4] = [[0, 0, 1000, 1], [1, -1, 1, -1], [1200, 90, 1500, 70]]
    original = example.copy()
    cut = observation_window(example)
    assert np.array_equal(example, original)
    assert np.array_equal(cut[0, 1, :5], [1, -1, 1, 0, 0])
    try:
        observation_window(example.transpose(0, 2, 1))
    except ValueError:
        pass
    else:
        raise AssertionError("Wrong channel axis was accepted")
    raw = np.load(args.ppi, allow_pickle=False) if args.ppi else example
    clipped = observation_window(raw)
    transform = Model_30pktTCNET_256_Weights.DEFAULT.transforms["ppi_transform"]
    transformed = transform(clipped.copy())
    assert np.array_equal(transformed[:, 1], clipped[:, 1])
    assert (transformed.transpose(0, 2, 1)[clipped[:, 1] == 0] == 0).all()
    checkpoint = ROOT / "models/30pktTCNET_256_CESNET_QUIC22_Week46_Domains.pth"
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    arcface = state.pop("arcface_module.W", None)  # Official factory removes this pretraining-only head.
    torch.manual_seed(0)
    torch.set_num_threads(1)
    model = model_30pktTCNET_256()
    matched = model.load_state_dict(state, strict=True)
    model.eval()
    x = torch.from_numpy(transformed.copy()).float()
    with torch.inference_mode():
        embedding = model(x)
        features = model.backbone_model(x, None)
        head = torch.nn.Linear(features.shape[1], 6)
        logits = head(features)
    assert embedding.shape == (len(x), 256) and features.shape == (len(x), 448)
    assert logits.shape == (len(x), 6) and torch.isfinite(logits).all()
    assert torch.isfinite(embedding).all() and torch.isfinite(features).all()
    result = {
        "check": "real-data input smoke" if args.ppi else "synthetic input smoke",
        "input_path": str(args.ppi) if args.ppi else None,
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "checkpoint_bytes": checkpoint.stat().st_size,
        "strict_load": str(matched),
        "removed_pretraining_head_shape": list(arcface.shape) if arcface is not None else None,
        "versions": {n: importlib.metadata.version(n) for n in ["cesnet-models", "torch", "numpy", "scikit-learn"]},
        "transform": transform.to_dict(),
        "wrapper_parameters": sum(p.numel() for p in model.parameters()),
        "backbone_parameters": sum(p.numel() for p in model.backbone_model.parameters()),
        "backbone_plus_untrained_6class_head_parameters": sum(p.numel() for p in model.backbone_model.parameters()) + sum(p.numel() for p in head.parameters()),
        "input_shape": list(x.shape), "kept_packets": (transformed[:, 1] != 0).sum(axis=1).tolist(),
        "embedding_shape": list(embedding.shape), "backbone_shape": list(features.shape),
        "untrained_logits_shape": list(logits.shape), "finite_outputs": True,
        "accuracy_evaluated": False,
        "limitation": "New 6-class head is random; no training, performance, calibration, or latency claim.",
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
