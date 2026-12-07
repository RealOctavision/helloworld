"""Paired, interleaved end-to-end PPI-to-class CPU microbenchmark of selected model."""
import platform
import statistics
import time
from repr_model import AREA, SEEDS, load_model, load_representation, np, rc, torch
from setup_kd import BASE, setup, timestamp

@torch.inference_mode()
def main():
    lock=rc.read(AREA/"lock.json")
    rng=np.random.default_rng(2026110724)
    rows=[]
    for source in SEEDS:
        original=load_model("KD",source)
        selected=load_representation(source,lock["selected"])
        models={"B":original,"selected":selected}
        path=BASE/f"recent_{source}.npz"
        with np.load(path) as data:
            all_x=data["X"]
        for batch_size,warmup,repeats in ((1,100,1500),(256,10,60)):
            def invoke(model,x):
                return model(torch.as_tensor(x,dtype=torch.float32)).softmax(1).argmax(1)
            for j in range(warmup):
                xx=all_x[rng.integers(0,len(all_x),batch_size)]
                for model in models.values():
                    invoke(model,xx)
            times={name:[] for name in models}
            for j in range(repeats):
                xx=all_x[rng.integers(0,len(all_x),batch_size)]
                order=list(models)
                if rng.integers(2):
                    order.reverse()
                for name in order:
                    tick=time.perf_counter_ns()
                    invoke(models[name],xx)
                    times[name].append((time.perf_counter_ns()-tick)/1e6)
            for name,values in times.items():
                p50,p95=np.percentile(values,[50,95])
                rows.append(dict(source=source,model=name,batch=batch_size,warmups=warmup,repeats=repeats,
                                 median_ms=p50,p95_ms=p95,rows_per_second=batch_size*1000/np.mean(values),
                                 measurements_ms=values))
        print("bench",source,[(r["model"],r["batch"],round(r["median_ms"],4)) for r in rows if r["source"]==source],flush=True)
    rc.dump(AREA/"benchmark.json",dict(completed=timestamp(),lock_sha256=rc.sha(AREA/"lock.json"),
            selected=lock["selected"],platform=platform.platform(),machine=platform.machine(),processor=platform.processor(),
            torch=str(torch.__version__),threads=torch.get_num_threads(),latency=rows,
            measured_from="Precomputed raw [batch,3,30] float32 NumPy PPI; conversion, neural feature path, readout and argmax.",
            concurrency="Single-threaded module with other overnight jobs potentially contending for the host."))


if __name__=="__main__":
    setup()
    main()
