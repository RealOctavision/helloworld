"""Worker: python runner.py STAGE WORKER_ID. Several workers can share a queue (claims via mkdir lock)."""
import subprocess, sys, json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY = sys.executable
STAGE1 = {
    'base': '', 'seg3': 'readout=seg3', 'seg6': 'readout=seg6', 'flatten': 'readout=flatten',
    'attention': 'readout=attention', 'exchange': 'readout=exchange', 'direction': 'readout=direction',
    'posemb': 'pos=1', 'dil1222': 'dil=1222', 'dil1244': 'dil=1244', 'depth2': 'depth=2', 'depth3': 'depth=3',
    'depth5': 'depth=5', 'depth6': 'depth=6', 'wide': 'hidden=1024',
}


def jobs(stage):
    if stage == '1':
        return [(f'{arm}_s{seed}', spec, seed, []) for seed in (815, 816, 817) for arm, spec in STAGE1.items()]
    return [tuple(j) for j in json.loads((HERE / f'stage{stage}_jobs.json').read_text())]


def main():
    stage, worker = sys.argv[1], sys.argv[2]
    (HERE / 'locks').mkdir(exist_ok=True); (HERE / 'logs').mkdir(exist_ok=True)
    for name, spec, seed, extra in jobs(stage):
        if (HERE / 'runs' / name / 'result.json').exists():
            continue
        try:
            (HERE / 'locks' / name).mkdir()
        except FileExistsError:
            continue
        with open(HERE / 'logs' / f'{name}.log', 'w') as log:
            rc = subprocess.call([PY, 'train.py', '--name', name, '--spec', spec, '--seed', str(seed), *extra],
                                 cwd=HERE, stdout=log, stderr=subprocess.STDOUT)
        print(worker, name, 'rc', rc, flush=True)
        if rc != 0:
            (HERE / 'locks' / name).rmdir()  # allow retry


if __name__ == '__main__':
    main()
