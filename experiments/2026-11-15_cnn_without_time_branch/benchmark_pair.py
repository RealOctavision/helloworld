"""Paired end-to-end latency benchmark after training and evaluation finish."""
import platform, subprocess, sys
from core import *
from predict import canonical, decisions, Predictor


def main():
    setup(4)
    if not (HERE/'converted/comparison.json').exists():
        subprocess.run([sys.executable,'-B','-u',str(HERE/'conversion_control.py')],check=True)
    root = json.loads((HERE/'PROTOCOL.json').read_text())
    old_run = Path(root['baseline_run'])
    parent = old_run.parent.parent
    old_record = next(r for r in json.loads((parent/'frozen_selection.json').read_text())['candidates']
                      if r['run'] == old_run.name)
    new_record = json.loads((HERE/'frozen_selection.json').read_text())['candidates'][0]
    converted_record=json.loads((HERE/'converted/frozen_selection.json').read_text())['candidates'][0]
    runs = {'baseline': (old_run, old_record, False),
            'physical': (Path(new_record['run_path']), new_record, True),
            'converted': (Path(converted_record['run_path']), converted_record, True)}
    models, biases, sizes = {}, {}, {}
    exported = HERE/'weights'; exported.mkdir(exist_ok=True)
    for key, (run, rec, physical) in runs.items():
        assert sha(run/'best.pt') == rec['checkpoint_sha256']
        assert sha(rec['bias_file']) == rec['bias_sha256']
        ck = torch.load(run/'best.pt', map_location='cpu', weights_only=True)
        model = Classifier(initial='scratch') if physical else ReferenceClassifier(
            815, 'no_ipt', 'mlp', 'scratch', 'train')
        model.load_state_dict(ck['state'], strict=True); models[key] = model.eval()
        biases[key] = json.loads(Path(rec['bias_file']).read_text())
        torch.save(model.state_dict(), exported/f'{key}.pt')
        sizes[key] = {'parameters': sum(p.numel() for p in model.parameters()),
                      'state_tensor_bytes': sum(v.numel()*v.element_size() for v in model.state_dict().values()),
                      'serialized_weights_bytes': (exported/f'{key}.pt').stat().st_size,
                      'input_float32_bytes_per_flow': (2 if physical else 3)*30*4}
    source = np.load(DATA/'X.npy', mmap_mode='r')
    ix = np.load(DATA/'calibration_probe.npy')[:4096]
    raw = np.array(source[ix], dtype='f4')
    observations, summary = [], []
    for device in ['cpu', 'mps']:
        if device == 'mps' and not torch.backends.mps.is_available(): continue
        for model in models.values(): model.to(device)
        sync = torch.mps.synchronize if device == 'mps' else lambda: None
        def call(key, values):
            physical = key != 'baseline'
            part = canonical(values[:, 1:] if physical else values, physical)
            logits = models[key](torch.as_tensor(part, device=device)).cpu().numpy()
            return decisions(logits, biases[key], part, physical)
        with torch.inference_mode():
            # Check the public two-channel predictor against saved calibration scores.
            if device == 'cpu':
                pred = call('physical', raw[:2048])
                api = Predictor(device='cpu', threads=4)
                assert np.array_equal(api.predict(raw[:2048, 1:]), pred)
                del api
                api=Predictor(device='cpu',threads=4,variant='converted')
                assert np.array_equal(api.predict(raw[:2048,1:]),call('converted',raw[:2048]))
                del api
                full_ix = np.load(DATA/'calibration_indices.npy')
                loc = np.searchsorted(full_ix, ix[:2048]); assert np.array_equal(full_ix[loc], ix[:2048])
                log = np.load(HERE/'full_calibration'/new_record['run']/'logits.npy', mmap_mode='r')[loc]
                expected = decisions(log, biases['physical'], raw[:2048, 1:])
                assert np.array_equal(pred, expected)
                # A missing-time API must reject the old three-channel input.
                try: canonical(raw[:1])
                except ValueError: pass
                else: raise AssertionError('Three-channel input was accepted')
            for batch in [1, 256]:
                for _ in range(20):
                    for key in runs: call(key, raw[:batch])
                sync()
                timings = {k: [] for k in runs}
                for rep in range(120):
                    start = (rep*batch) % (len(raw)-batch+1)
                    values = raw[start:start+batch]
                    order = list(runs);shift=rep%len(order);order=order[shift:]+order[:shift]
                    for key in order:
                        sync(); begin = time.perf_counter_ns()
                        call(key, values); sync()
                        ms = (time.perf_counter_ns()-begin)/1e6
                        timings[key].append(ms)
                        observations.append({'device':device,'batch':batch,'repeat':rep,'model':key,'ms':ms})
                for key, values in timings.items():
                    row = {'device':device,'batch':batch,'model':key,'repeats':len(values),
                           'p50_ms':float(np.median(values)),'p95_ms':float(np.percentile(values,95)),
                           'block_p50_ms':[float(np.median(values[i:i+30])) for i in range(0,120,30)],
                           'flows_per_second_at_median':float(batch*1000/np.median(values))}
                    summary.append(row); print('BENCH',json.dumps(row),flush=True)
        for model in models.values():model.cpu()
        if device=='mps':torch.mps.empty_cache()
    dump(HERE/'benchmark.json',{'sizes':sizes,'rows':summary,'observations':observations,
        'hardware':{'platform':platform.platform(),'machine':platform.machine(),'torch':torch.__version__,
                    'cpu':subprocess.check_output(['sysctl','-n','machdep.cpu.brand_string'],text=True).strip(),
                    'memory_bytes':int(subprocess.check_output(['sysctl','-n','hw.memsize'],text=True)),
                    'threads':4,'dtype':'float32'},
        'method':'120 rotating-order repeats of all3 models after20 warmups/model; explicit GPU sync; canonical validation, clipping/padding, tensor transfer, model, CPU logits and fixed decision bias/argmax included',
        'excludes':'PCAP parsing, disk I/O, model load and wait for first30 packets; not a line-rate guarantee',
        'sanity':'Public two-channel Predictor and benchmark call agree on2048 rows; both agree with stored calibration decisions; old3-channel API rejected'})


if __name__=='__main__': main()
