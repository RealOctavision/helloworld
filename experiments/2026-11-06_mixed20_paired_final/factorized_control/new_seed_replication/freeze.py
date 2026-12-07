"""Lock input, source, and the identical optimizer loop before new-seed fitting."""
import ast
import json
from pathlib import Path
import time
from teacher import HERE,SCHOOL,ROOT,digest,write_json
def training_epoch(source):
    tree=ast.parse(source.read_text())
    active=[n for n in ast.walk(tree) if isinstance(n,ast.For) and isinstance(n.target,ast.Name) and n.target.id=="epoch"]
    assert len(active)==1
    return ast.dump(active[0])
def build():
    source=HERE.parent
    original=json.loads((source/"design_lock.json").read_text())
    assert all(digest(source/k)==v for k,v in original["spec_files_sha256"].items())
    assert training_epoch(source/"fit.py")==training_epoch(HERE/"student.py")
    files=[HERE/f for f in ("PROTOCOL.md","teacher.py","student.py","prepare.py","inputs/manifest.json")]
    files += [SCHOOL/f for f in ("main_frozen.json","training.py","data.py","models.py","config.json","colab_main.py")]
    files += [source/f for f in ("PROTOCOL.md","fit.py","factor_model.py","design_lock.json")]
    out=HERE/"series_design_lock.json"
    if out.exists():raise FileExistsError(out)
    write_json(out,dict(frozen_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),seeds=list(range(206,211)),
        sha256={str(f.relative_to(ROOT)):digest(f) for f in files},student_epoch_loop_ast_equal=True,
        source_seed201_exact_fields=json.loads((HERE/"inputs/manifest.json").read_text())["seed201_all_fields_in_order_exact"],
        local_backend="CPU, FP32, two threads M2, deterministic, NNPACK disabled; local torch versus A100",
        note="Original factorized D_KD fixed; evaluation months and historical cohort known."))
if __name__=="__main__":build()
