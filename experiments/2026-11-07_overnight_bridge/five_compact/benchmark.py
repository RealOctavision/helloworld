"""Contended single-thread end-to-end model evaluation on train-only timing inputs."""
from compress import *
from assess_compact import full_model,table
from time import perf_counter_ns
from collections import defaultdict
import gc,platform

def record_size(seed):
    cell=paired.cell_path(KEY,seed);d=q.lib.Teacher(20)
    d.load_state_dict(torch.load(cell/"single.pt",weights_only=True,map_location="cpu"))
    ex=q.TemporalFeatures(d.eval(),20)
    h=torch.load(cell/"global_raw_temporal.pt",weights_only=True,map_location="cpu")
    head=q.FeatureHead(len(h["mean"]),20);head.load_state_dict(h["model"])
    parts=(d,ex.pub.backbone,head)
    size=[sum(z.numel() for z in module.parameters()) for module in parts]
    assert size==list(TEACHER_COMPONENTS.values())
    live_bytes=sum(z.numel()*z.element_size() for module in parts for z in module.state_dict().values())
    live_bytes+=sum(z.numel()*z.element_size() for z in (h["mean"],h["std"],*ex.proj.values()))
    return live_bytes

def main():
    m.setup();lock=q.read(HERE/"weights_lock.json");assert q.sha(HERE/"design_lock.json")==lock["design"]
    records=[];bench=[]
    for seed in SEEDS:
        x,_,ids=paired.data(KEY,seed);x=x[np.random.default_rng(856).choice(len(x),256,False)]
        _,predict=paired.teacher_parts(KEY,seed)
        def t(a):return predict(a)[1].argmax(1)
        funcs={"teacher":t};tx=record_size(seed)
        records.append(dict(seed=seed,arm="teacher",params=sum(TEACHER_COMPONENTS.values()),active_bytes=tx))
        for arm in ("full_KD","rank72_KD","prefix2_KD"):
            model=full_model(seed,"KD") if arm=="full_KD" else release(seed,arm)
            packed=sum(z.numel()*z.element_size() for z in model.state_dict().values())
            records.append(dict(seed=seed,arm=arm,params=sum(z.numel() for z in model.parameters()),active_bytes=packed))
            def student(a,net=model):
                return q.infer(net,a,256).argmax(1)
            funcs[arm]=student
        for batch,trials in ((1,75),(64,16)):
            for f in funcs.values():f(x[:batch]);f(x[:batch])
            times=defaultdict(list);rng=np.random.default_rng(3544+seed+batch)
            for i in range(trials):
                xx=x[(np.arange(batch)+i*7)%len(x)]
                for k in rng.permutation(list(funcs)):
                    tick=perf_counter_ns();ans=funcs[k](xx);ns=perf_counter_ns()-tick
                    assert len(ans)==len(xx)
                    times[k].append(ns/1e6)
            for k,vals in times.items():
                p50=np.median(vals);bench.append(dict(seed=seed,arm=k,batch=batch,trials=trials,median_ms=p50,
                    p95_ms=np.quantile(vals,.95),median_us_flow=1000*p50/batch,
                    throughput_per_s=1000*batch/p50,teacher_over_student=np.median(times["teacher"])/p50))
        del funcs,predict;gc.collect()
    table(HERE/"latency.csv",bench);table(HERE/"active_state.csv",records)
    q.dump(HERE/"benchmark_environment.json",{"threads":1,"platform":platform.platform(),"loadavg_end":os.getloadavg(),
        "inputs":"256 within-own-training-bank canonical packets for each seed. Warm-up excluded, method order shuffled per batch, concurrent research loads possible; feature construction and score production included; disk load excluded."})
if __name__=="__main__":main()
