"""Measure warm single-process CPU prediction and equivalent lossless packaging."""
import json
import platform
import sys
import tempfile
import time
import zipfile
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from models import BUNDLE, DATA, HERE, Predictor, setup
from predict import AppClassifier
from classify import ApplicationClassifier


def model_bytes():
    r = json.loads((BUNDLE / "manifest.json").read_text())["models"]["whole_flow_with_ipt"]
    paths = [BUNDLE / "assets" / (r["cnn"] + "_" + r["arm"] + ".pt"),
             BUNDLE / "runs" / r["run"] / "model.ubj", BUNDLE / r["bias_file"]]
    with tempfile.TemporaryFile() as f:
        with zipfile.ZipFile(f, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
            for path in paths:
                archive.write(path, path.name)
        compressed = f.tell()
    return {"original_bytes": sum(p.stat().st_size for p in paths), "original_deflate_bytes": compressed,
            "original_component_bytes": {p.name: p.stat().st_size for p in paths}}


def run(distilled_only=False,all_models=False):
    setup(2)
    src = DATA / "test"
    xx, ss, ee = [np.load(src / (k + ".npy"), mmap_mode="r") for k in ("X", "s", "extra")]
    models = {}
    if not distilled_only:
        base = Predictor("whole_flow_with_ipt", version="new")
        primary = ApplicationClassifier()
        models = {"original": lambda x, s, e: base.predict(x, s), "rerank": primary.predict}
    packages = ("accurate","distilled") if distilled_only else (("accurate","distilled","compact") if all_models else ("accurate","compact"))
    for name in packages:
        model = AppClassifier(HERE / "deploy" / (name + ".quicmodel"))
        models[name] = lambda x, s, e, m=model: m.predict(x, s)
    sizes = {} if distilled_only else (json.loads((HERE/"benchmark.json").read_text()) if all_models else model_bytes())
    result = {**sizes, "hardware": platform.machine(), "threads": 2, "latency": {}}
    rng = np.random.default_rng(7291)
    for size, rounds in ((1, 120), (128, 50)):
        batches = [(xx[i:i+size].copy(), ss[i:i+size].copy(), ee[i:i+size].copy())
                   for i in rng.integers(0, len(xx)-size, size=rounds)]
        times = {name: [] for name in models}
        for model in models.values():
            for inputs in batches[:6]:
                model(*inputs)
        for inputs in batches:
            for name in rng.permutation(list(models)):
                start = time.perf_counter_ns()
                pred = models[name](*inputs)
                times[name].append((time.perf_counter_ns() - start) / 1e6)
                assert len(pred) == size
        result["latency"][str(size)] = {
            name: dict(median_ms=float(np.median(ms)), p95_ms=float(np.percentile(ms, 95)),
                       flows_per_second=1000*size/float(np.median(ms)), rounds=rounds)
            for name, ms in times.items()
        }
    target = HERE / ("benchmark_distilled.json" if distilled_only else ("benchmark_all.json" if all_models else "benchmark.json"))
    target.write_text(json.dumps(result, indent=2))
    print(result["latency"], flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        run("--distilled" in sys.argv,"--all" in sys.argv)
