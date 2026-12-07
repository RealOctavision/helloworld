import pathlib, hashlib, json, subprocess, sys, time, datetime
root = pathlib.Path('/content/quic_autoloop_20261001')
code = root / 'code'
source = '"""Matched n5000 CE/KD on three seeds, including fixed SIZE stress."""\nimport argparse\nimport csv\nimport json\nfrom pathlib import Path\nimport statistics\nimport time\nimport numpy as np\n\nfrom run_pretrain_followup import finite_numbers\nfrom run_student_followup import configuration, paired_gain\n\n\ndef configs_for(selected, teacher, seed, alpha):\n    assert teacher[\'config\'][\'seed\']==seed and teacher[\'config\'][\'budget\']==5000\n    return [configuration(selected,seed=seed,budget=5000),\n            configuration(selected,\'public5000\',teacher,seed=seed,budget=5000,alpha=alpha)]\n\n\ndef main(root):\n    import torch\n    import runner, student_lab, teacher_lab, pretrain_lab, generalization_lab\n    import run_scale_confirmation, run_student_stage\n\n    root=root.resolve(); work=root/\'expanded\'; report=root/\'student_scale_confirmation\'\n    read=lambda p:json.loads(p.read_text())\n    previous,base,scale=[read(work/name) for name in [\'student_followup_summary.json\',\'student_summary.json\',\'scale_confirmation_summary.json\']]\n    assert all(x[\'status\']==\'stage_complete\' for x in [previous,base,scale])\n    alpha=previous[\'selected\'][\'alpha\']\n    assert alpha==.5\n    manifest=read(work/\'data_manifest.json\')\n    run_scale_confirmation.check_data_contract(manifest)\n    runner.legacy.CLASSES=manifest[\'classes\']\n    runner.legacy.CHECKPOINT=work/\'30pktTCNET_256_CESNET_QUIC22_Week46_Domains.pth\'\n    assert runner.legacy.digest(runner.legacy.CHECKPOINT)==teacher_lab.PUBLIC_SHA256\n    hashes={name:runner.legacy.digest(work/name) for name in [\'validation.npz\',*[f\'train_seed{s}.npz\' for s in [42,43,44]]]}\n    assert all(sha==manifest[\'artifacts\'][name] for name,sha in hashes.items())\n    assert torch.cuda.is_available() and \'A100\' in torch.cuda.get_device_name(0)\n    torch.set_num_threads(2)\n    torch.backends.cudnn.benchmark=False\n    torch.backends.cudnn.deterministic=True\n    torch.backends.cuda.matmul.allow_tf32=False\n    torch.backends.cudnn.allow_tf32=False\n    configs=[]\n    for seed in [42,43,44]:\n        matches=[r for r in scale[\'rows\'] if r[\'config\'][\'seed\']==seed and r[\'config\'][\'budget\']==5000]\n        assert len(matches)==1\n        teacher=run_student_stage.teacher_run(work,matches[0][\'config\'])\n        configs += [student_lab.settings(c) for c in configs_for(base[\'selected\'],teacher,seed,alpha)]\n    assert all((runner.output_dir(work,c)/\'metrics.json\').exists() for c in configs[:2]), \'Reuse both seed42 fits\'\n    plan=dict(configs=configs,seeds=[42,43,44],new_run_limit=4,cached_seed42=True,\n        data_sha256=hashes,variants=[\'baseline\',\'size0.95\',\'size1.05\'],\n        source_sha256={Path(p).name:runner.legacy.digest(p) for p in\n            [__file__,student_lab.__file__,teacher_lab.__file__,runner.__file__,runner.legacy.__file__,\n             pretrain_lab.__file__,generalization_lab.__file__,run_student_stage.__file__,\n             __import__(\'run_student_followup\').__file__,__import__(\'run_pretrain_followup\').__file__]},\n        input_sha256={name:runner.legacy.digest(work/name) for name in [\'student_followup_summary.json\',\'student_summary.json\',\'scale_confirmation_summary.json\']},\n        selection=\'Existing selected width2/batch128/lr.003/tau2/alpha.5; February checkpoint selection only; stress is diagnostic\',\n        limit=\'Three downstream seeds; teachers use matched seed and same5000 labeled rows/class. No extra teacher-label advantage. Repeated February exploratory comparison.\')\n    report.mkdir(exist_ok=True)\n    if (report/\'plan.json\').exists():\n        assert read(report/\'plan.json\')==plan, \'Confirmation identity changed\'\n    else:\n        runner.atomic_json(report/\'plan.json\',plan)\n    with np.load(work/\'validation.npz\',allow_pickle=False) as a:\n        val=dict(a)\n    rows=[]; gains=[]; current=None\n    try:\n        for config in configs:\n            current=config\n            runner.atomic_json(report/\'progress.json\',dict(status=\'running\',current=current,completed=len(rows),updated_unix=time.time()))\n            record=student_lab.train_one(work,config)\n            assert record[\'status\']==\'complete\' and record[\'config\']==config\n            finite_numbers(record)\n            out=runner.output_dir(work,config)\n            with (out/\'history.csv\').open(newline=\'\') as stream:\n                finite_numbers([{k:float(v) for k,v in r.items()} for r in csv.DictReader(stream)])\n            pretrain_lab.finite_state(torch.load(out/\'best.pt\',weights_only=True,map_location=\'cpu\'))\n            model,loaded,_=generalization_lab.load_run(work,out,\'cuda\')\n            metrics={}; predictions=dict(id=val[\'id\'],y=val[\'y\'])\n            for variant in plan[\'variants\']:\n                pred=generalization_lab.scores(model,val[\'X\'],loaded,\'cuda\',variant).argmax(1).numpy()\n                metrics[variant]=runner.metrics(val[\'y\'],pred)\n                predictions[variant]=pred\n            assert metrics[\'baseline\'][\'macro_f1\']==record[\'val\'][\'macro_f1\']\n            prediction_path=report/f\'seed{config["seed"]}_{config["model"]}_predictions.npz\'\n            np.savez_compressed(prediction_path,**predictions)\n            row=dict(config=config,val=record[\'val\'],stress=metrics,initial_main_sha256=record[\'initial_main_sha256\'],\n                checkpoint_sha256=record[\'checkpoint_sha256\'],run_dir=str(out),epochs_run=record[\'epochs_run\'],\n                optimization_seconds=record[\'optimization_seconds\'],reused=config[\'seed\']==42,\n                predictions_sha256=runner.legacy.digest(prediction_path))\n            finite_numbers(row); rows.append(row)\n            if config[\'model\']==\'M5\':\n                gains.append(paired_gain(rows[-2],row))\n            runner.atomic_json(report/\'summary.json\',dict(status=\'running\',rows=rows,paired_gains=gains,plan=plan))\n            print(\'STUDENT_SCALE_CONFIRMATION_RESULT\',json.dumps(dict(seed=config[\'seed\'],model=config[\'model\'],\n                f1={k:v[\'macro_f1\'] for k,v in metrics.items()})),flush=True)\n            del model\n            torch.cuda.empty_cache()\n        assert len(rows)==6 and len(gains)==3\n        summary={}\n        for variant in plan[\'variants\']:\n            groups={model:[r[\'stress\'][variant][\'macro_f1\'] for r in rows if r[\'config\'][\'model\']==model] for model in [\'M3\',\'M5\']}\n            differences=[b-a for a,b in zip(groups[\'M3\'],groups[\'M5\'])]\n            summary[variant]=dict(groups={k:dict(values=v,mean=statistics.mean(v),sd=statistics.stdev(v)) for k,v in groups.items()},\n                paired_gain=dict(values=differences,mean=statistics.mean(differences),sd=statistics.stdev(differences),all_positive=all(x>0 for x in differences)))\n        runner.atomic_json(report/\'summary.json\',dict(status=\'stage_complete\',rows=rows,paired_gains=gains,plan=plan,conditions=summary))\n        runner.atomic_json(report/\'progress.json\',dict(status=\'stage_complete\',completed=6))\n        print(\'STUDENT_SCALE_CONFIRMATION_COMPLETE\',json.dumps(summary),flush=True)\n    except Exception as error:\n        runner.atomic_json(report/\'summary.json\',dict(status=\'failed\',rows=rows,current=current,plan=plan,error=str(error)))\n        raise\n\n\ndef self_check():\n    import student_lab\n    root=Path(__file__).parent/\'current_runtime_results/expanded\'\n    read=lambda p:json.loads(p.read_text())\n    original=read(root/\'student_summary.json\')\n    followup=read(root/\'student_followup_summary.json\')\n    scale=read(root/\'scale_confirmation_summary.json\')\n    teacher=next(r for r in scale[\'rows\'] if r[\'config\'][\'seed\']==42 and r[\'config\'][\'budget\']==5000)\n    teacher=dict(config=teacher[\'config\'],path=teacher[\'run_dir\']+\'/best.pt\',sha256=teacher[\'checkpoint_sha256\'])\n    configs=[student_lab.settings(c) for c in configs_for(original[\'selected\'],teacher,42,followup[\'selected\'][\'alpha\'])]\n    for config in configs:\n        saved=read(root/\'runs/seed42_n5000\'/config[\'name\']/\'metrics.json\')\n        assert config==saved[\'config\'], \'Changed the existing seed42 condition\'\n    assert len({(c[\'model\'],c[\'name\']) for c in configs})==2\n    assert json.loads(json.dumps(configs))==configs\n    try:\n        configs_for(original[\'selected\'],teacher,43,.5)\n    except AssertionError:\n        pass\n    else:\n        raise AssertionError(\'Mismatched teacher seed accepted\')\n    print(\'PASS: actual saved seed42 CE/KD configs unchanged, distinct paths, JSON roundtrip and matched teacher seeds\')\n\n\nif __name__==\'__main__\':\n    parser=argparse.ArgumentParser(description=__doc__)\n    parser.add_argument(\'--root\',type=Path)\n    parser.add_argument(\'--self-check\',action=\'store_true\')\n    args=parser.parse_args()\n    if args.self_check:\n        self_check()\n    elif args.root is None:\n        parser.error(\'--root required\')\n    else:\n        main(args.root)\n'
script = code / 'run_student_scale_confirmation.py'
assert hashlib.sha256(source.encode()).hexdigest() == '08e27b6c2699f53ec5c8f1cc96027453e0a347ae4aa8771cdad49dfbf2dc1f39'
if script.exists():
    assert script.read_text() == source, 'Student confirmation driver changed'
else:
    script.write_text(source)
assert json.loads((root / 'expanded/student_followup_summary.json').read_text())['status'] == 'stage_complete'
sys.path.insert(0, str(code))
import runner
state, log = root / 'student_scale_confirmation_queue.json', root / 'student_scale_confirmation.log'
if state.exists():
    saved = json.loads(state.read_text())
    if saved['status'] == 'running':
        assert not pathlib.Path('/proc/' + str(saved['pid'])).exists(), 'Existing student confirmation worker is alive'
with log.open('a') as stream:
    student_scale_process = subprocess.Popen([sys.executable, '-u', str(script), '--root', str(root)],
        cwd=code, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
runner.atomic_json(state, dict(status='running', pid=student_scale_process.pid, driver_sha256='08e27b6c2699f53ec5c8f1cc96027453e0a347ae4aa8771cdad49dfbf2dc1f39'))
print('STUDENT_SCALE_CONFIRMATION_STARTED', student_scale_process.pid, flush=True)
previous = None
while student_scale_process.poll() is None:
    time.sleep(20)
    print('STUDENT_SCALE_CONFIRMATION_ACTIVE', datetime.datetime.now(datetime.timezone.utc).isoformat(),
          student_scale_process.pid, 'poll', student_scale_process.poll(), flush=True)
    tail = log.read_text()[-2000:]
    if tail != previous:
        print(tail, flush=True)
        previous = tail
exit_code = student_scale_process.wait()
runner.atomic_json(state, dict(status='stage_complete' if exit_code == 0 else 'failed', pid=student_scale_process.pid,
    exit_code=exit_code, driver_sha256='08e27b6c2699f53ec5c8f1cc96027453e0a347ae4aa8771cdad49dfbf2dc1f39'))
assert exit_code == 0, log.read_text()[-5000:]
assert json.loads((root / 'student_scale_confirmation/summary.json').read_text())['status'] == 'stage_complete'
print('STUDENT_SCALE_CONFIRMATION_QUEUE_COMPLETE', flush=True)

import base64, gzip, hashlib, json, pathlib

backup_root = pathlib.Path('/content/quic_autoloop_20261001')
assert (backup_root / 'expanded').is_dir(), 'Research runtime is missing'
runtime_records = {str(p.relative_to(backup_root)): p.read_text()
                   for p in sorted(backup_root.rglob('*'))
                   if p.is_file() and p.suffix in ['.json', '.csv']}
runtime_snapshot = gzip.compress(json.dumps(runtime_records, ensure_ascii=False).encode(), compresslevel=9)
assert json.loads(gzip.decompress(runtime_snapshot)) == runtime_records
print('STUDENT_CONFIRMATION_METADATA_BACKUP_BEGIN')
print(json.dumps(dict(files=len(runtime_records), bytes=len(runtime_snapshot),
                     sha256=hashlib.sha256(runtime_snapshot).hexdigest())))
print(base64.b64encode(runtime_snapshot).decode())
print('STUDENT_CONFIRMATION_METADATA_BACKUP_END')

confirmation = json.loads((root / 'student_scale_confirmation/summary.json').read_text())
artifacts = []
for row in confirmation['rows']:
    if row['config']['seed'] == 42:
        continue
    artifact = pathlib.Path(row['run_dir']) / 'best.pt'
    raw = artifact.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == row['checkpoint_sha256']
    artifacts.append(dict(path=str(artifact.relative_to(root)), sha256=row['checkpoint_sha256'], bytes=len(raw),
        data=base64.b64encode(gzip.compress(raw, compresslevel=5)).decode()))
assert len(artifacts) == 4
print('STUDENT_CONFIRMATION_WEIGHTS_BEGIN')
print(json.dumps(artifacts))
print('STUDENT_CONFIRMATION_WEIGHTS_END')
