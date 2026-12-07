"""Bind this experiment's evaluator before historic modules extend sys.path."""
import importlib.util
from pathlib import Path
import runpy
import sys

HERE=Path(__file__).resolve().parent


def bind():
    local=str(HERE/'evaluate.py')
    prev=sys.modules.get('evaluate')
    if getattr(prev,'__file__',None)==local:return prev
    spec=importlib.util.spec_from_file_location('evaluate',local)
    module=importlib.util.module_from_spec(spec)
    sys.modules['evaluate']=module
    spec.loader.exec_module(module)
    return module


if __name__=='__main__':
    valid={'matrix','replicates','march_only','retrieval','extended_data','extended','overlap','evaluate','analyze','weight_audit','historical','service_effects','resources'}
    if len(sys.argv)<2 or sys.argv[1] not in valid:raise SystemExit(f'choose one of {sorted(valid)}')
    target=HERE/(sys.argv[1]+'.py');sys.argv=[str(target),*sys.argv[2:]]
    bind()
    if target.stem=='weight_audit' and (HERE/'analysis/weight_receipt.json').exists():
        import matrix
        assert matrix.q.read(HERE/'analysis/weight_receipt.json')['script']==matrix.q.sha(target)
        raise SystemExit(0)
    if target.stem in ('replicates','march_only') and sys.argv[1:]==['test']:
        import shared_public
        shared_public.activate()
    if target.stem=='replicates' and sys.argv[1:]==['fit']:
        import fit_priority
        import replicates
        replicates.m.setup()
        fit_priority.prefill()
        replicates.fit()
    else:
        runpy.run_path(str(target),run_name='__main__')
