"""Count rare-service flows in the M file that are used nowhere yet (not CNN train, not selection, not test).
These could be scored by the trained models out-of-sample and fed to the reranker."""
import numpy as np, tables, json, time
from pathlib import Path
H = Path(__file__).resolve().parent; E = H.parent
M = E.parent / 'side_experiments/2026-11-06_overnight53/data/source/CESNET-QUICEXT-25-M.h5'
names = json.loads((E / '2026-11-21_widehead_final/protocol.json').read_text())['cohorts']['all53']['classes']
used = np.unique(np.concatenate([np.load(E / '2026-11-18_final_headtohead' / s / 'id.npy') for s in ('train', 'selection')]))
rare = ['usercentrics', 'facebook-messenger', 'google-imasdk', 'google-drive', 'google-translate', 'google-fonts', 'google-docs',
        'joinhoney', 'connectad', 'cloudflare-cdnjs', 'dm-de', 'google-gstatic']
t = time.time(); tot = {}; fresh = {}
with tables.open_file(M) as h:
    nodes = sorted(h.root.flows._f_iter_nodes(), key=lambda n: n.name)
    print(nodes[0].dtype['APP'], flush=True)
    for j, node in enumerate(nodes):
        for lo in range(0, node.nrows, 1000000):
            r = node.read(lo, min(lo + 1000000, node.nrows), field=None)
            app = r['APP']; rid = r['ID']
            pos = np.minimum(np.searchsorted(used, rid), len(used) - 1); new = used[pos] != rid
            a, c = np.unique(app, return_counts=True)
            for k, v in zip(a, c): tot[k] = tot.get(k, 0) + int(v)
            a, c = np.unique(app[new], return_counts=True)
            for k, v in zip(a, c): fresh[k] = fresh.get(k, 0) + int(v)
        if j % 60 == 0: print(j, node.name, round(time.time() - t), flush=True)
json.dump({'total': {str(k): v for k, v in tot.items()}, 'fresh': {str(k): v for k, v in fresh.items()}}, open(H / 'rare_pool.json', 'w'))
print('APP values', len(tot), 'time', round(time.time() - t))
