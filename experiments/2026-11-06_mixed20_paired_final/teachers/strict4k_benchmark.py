"""Recompute resident 1-thread latency for both true teachers on the same 128 school flows."""
import hashlib
import json
import platform
import time

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from strict4k import COHORT, HERE, LEGACY, OUT, ROOT, SEEDS, StrictTeacher, public_encoder, read_rows, save_json
from teacher_features import load_teacher


def timed(fn, x):
    for i in range(100):
        fn(x[i % len(x):i % len(x) + 1])
    times = []
    for i in range(1000):
        j = i % len(x)
        start = time.perf_counter_ns()
        fn(x[j:j + 1])
        times.append((time.perf_counter_ns() - start) / 1e6)
    return dict(median_ms=float(np.median(times)), p95_ms=float(np.percentile(times, 95)),
                mean_ms=float(np.mean(times)), raw_ms=times)


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.nnpack.set_flags(False)
    val_ids, val_x, val_y = read_rows(LEGACY / "prepared" / COHORT / "validation.npz")
    rng = np.random.default_rng(20261030)
    ix = np.concatenate([rng.permutation(np.flatnonzero(val_y == c))[:6 + int(c < 8)] for c in range(20)])
    ix = rng.permutation(ix)
    assert len(ix) == 128
    x = torch.as_tensor(val_x[ix], dtype=torch.float32)
    hash_ids = hashlib.sha256(np.ascontiguousarray(val_ids[ix]).tobytes()).hexdigest()
    ref = LEGACY / "main_cpu_benchmark"
    report = dict(host=platform.platform(), torch=torch.__version__, threads=1, precision="float32",
                  batch=1, resident_memory_model=True, nnpack=False, warmup=100, timed=1000,
                  input_ids_sha256=hash_ids, includes="from resident raw [1,3,30], including teacher feature extraction and readout",
                  excludes="disk IO, packet waiting, network parsing, process start", seeds={})
    rep = public_encoder()
    for seed in SEEDS:
        orig, _ = load_teacher(COHORT, seed, public=False)
        head = StrictTeacher.restore(seed)
        ref_origin = ref / f"M2_s{seed}_n200"
        assert hash_ids == json.loads((ref_origin / "benchmark.json").read_text())["input_ids_sha256"]
        with np.load(OUT / "validation" / f"s{seed}.npz") as z:
            val_probs = z["prob"][ix]
        deployed = head.predict(rep(x))
        assert np.allclose(val_probs, deployed, atol=5e-5)
        agree = (val_probs.argmax(1) == deployed.argmax(1)).sum()
        public_file = ROOT / rep.metadata["checkpoint"]
        support_file = OUT / "weights" / f"s{seed}.npz"
        result = dict(strict=dict(public_artifact_bytes=public_file.stat().st_size,
                                  support_head_artifact_bytes=support_file.stat().st_size,
                                  source_artifacts_total_bytes=public_file.stat().st_size + support_file.stat().st_size,
                                  encoder_parameters=sum(p.numel() for p in rep.model.backbone.parameters()),
                                  supervised_linear_parameters=int(head.coef.size+head.bias.size),
                                  stored_support_embedding_values=head.support.numel(),
                                  stored_support_embedding_float32_bytes=head.support.numel()*head.support.element_size(),
                                  stored_support_ids=len(head.ids), stored_labels=len(head.labels),
                                  validation_batch_parity_n=int(agree)),
                      m2=dict(parameters=sum(p.numel() for p in orig.parameters()),
                              serving_artifact_bytes=(ref_origin / "inference_weights.pt").stat().st_size))
        methods = [("strict", lambda v:head.predict(rep(v))),("m2", orig)]
        if seed % 2 == 0:
            methods.reverse()
        for name,fn in methods:
            result[name]["latency"]=timed(fn,x)
        report["seeds"][str(seed)] = result
        save_json(OUT / "benchmark.json",report)
    print("see strict/benchmark.json",flush=True)


if __name__ == "__main__":
    with torch.inference_mode(), threadpool_limits(limits=1):
        main()
