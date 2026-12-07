import importlib.util
import sys

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from core import HERE, ROOT, PUBLIC, PUBLIC_SHA, digest


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    target = importlib.util.module_from_spec(spec)
    sys.modules[name] = target
    spec.loader.exec_module(target)
    return target


def configure():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.nnpack.set_flags(False)
    threadpool_limits(limits=1)
    assert digest(PUBLIC) == PUBLIC_SHA


cm = module('temporal_historical_common', ROOT / 'side_experiments/2026-11-05_mixed_nongoogle_transfer/common.py')
strict = module('temporal_strict_linear', ROOT / 'experiments/2026-11-06_mixed20_paired_final/teachers/strict4k.py')


def prefix(seed, transfer):
    torch.manual_seed(10000 + seed)
    result = cm.Prefix(20,3,transfer)
    assert sum(p.numel() for p in result.parameters()) == 443528
    return result
