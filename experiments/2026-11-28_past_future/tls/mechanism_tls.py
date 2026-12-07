"""TLS-Year22 flow-level view: macro recall gain (domain - wide, 3 seeds) on test flows whose SNI is one of the service's
training top groups ('seen') vs '*other*' ('rare/new'), for both test splits. Output: mechanism_tls.json"""
import json
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent; D = Path('<project>/tmp/second_dataset/tls_split')
G = json.loads((H / 'groups_tls.json').read_text()); owner = np.array(G['owner']); names = G['names']; c = owner.max() + 1
out = {}
for split in ('test', 'in_period'):
    z = np.load(D / f'{split}.npz'); y = z['y'].astype('i8'); sni = z['sni']; day = np.unique(z['day'], return_inverse=True)[1]; nd = day.max() + 1
    seen = np.zeros(len(y), bool)
    for k in range(c):
        rows = np.flatnonzero(y == k); top = {names[g].encode() for g in np.flatnonzero(owner == k) if names[g] != '*other*'}
        seen[rows] = [s in top for s in sni[rows]]
    ok = {a: np.mean([np.load(H / f'runs/{a}_{s}/{split}_pred.npy').astype('i8') == y for s in (811, 812, 813)], 0) for a in ('wide', 'domain')}
    B = np.random.default_rng(0).integers(0, nd, (1000, nd)); r = dict(seen_share=float(seen.mean()))
    for name, m in (('seen', seen), ('rare_new', ~seen)):
        acc = {}
        for a in ok:
            num = np.zeros((nd, c)); den = np.zeros((nd, c)); np.add.at(num, (day[m], y[m]), ok[a][m]); np.add.at(den, (day[m], y[m]), 1); acc[a] = (num, den)
        def sc(k):
            v = acc['wide'][1][k].sum(0) > 0
            return [100 * (acc[a][0][k].sum(0)[v] / acc[a][1][k].sum(0)[v]).mean() for a in ('domain', 'wide')]
        g, w = sc(slice(None)); bt = [np.subtract(*sc(k)) for k in B]
        r[name] = dict(flows=int(m.sum()), wide=w, domain=g, gain=g - w, ci=np.percentile(bt, [2.5, 97.5]).tolist())
    out[split] = r
print(json.dumps(out, indent=1)); (H / 'mechanism_tls.json').write_text(json.dumps(out, indent=1) + '\n')
