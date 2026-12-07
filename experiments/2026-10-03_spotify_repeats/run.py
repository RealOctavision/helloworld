"""Reuse the checked document probe with a separate frozen repetition plan."""
import importlib.util
from pathlib import Path
import sys
import torch
HERE=Path(__file__).resolve().parent
mode=sys.argv[1]
assert mode in ['capture','analyze']
source=HERE.parent/'2026-10-03_document_probe'/('capture.py' if mode=='capture' else 'analyze.py')
spec=importlib.util.spec_from_file_location('document_probe_'+mode,source)
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
module.HERE=HERE
if mode=='analyze':
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    with torch.inference_mode(),torch.backends.nnpack.flags(enabled=False):module.main()
else:module.main()
