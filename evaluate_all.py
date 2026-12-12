"""Evaluate stored scores with label-free thresholds (and oracle thresholds for comparison only)."""
import os, sys, json, glob
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from common import (MACHINES, SMD, thr_percentile, thr_pot, thr_oracle_best_f1, evaluate, aggregate,
                    point_adjust, prf)

BASE = os.environ.get('SG_DIR', os.path.dirname(os.path.abspath(__file__)))
ROOT = f'{BASE}/scores'


def thr_oracle_pa(scores, y, n_grid=200):
    """Threshold maximising point-adjusted F1 on test labels, separately for each machine:
    the common literature protocol."""
    cands = np.unique(np.quantile(scores, np.linspace(0.5, 0.9999, n_grid)))
    best, bt = -1, cands[-1]
    for t in cands:
        f = prf(point_adjust(scores > t, y), y)[2]
        if f > best:
            best, bt = f, t
    return float(bt)


def interp_labels(name):
    out = []
    for line in open(os.path.join(SMD, 'interpretation_label', name + '.txt')):
        rng, dims = line.strip().split(':')
        s, e = map(int, rng.split('-'))
        out.append((s, e, [int(d) - 1 for d in dims.split(',') if d]))
    return out


def hitrate(dim_scores, name, p=1.0):
    hits = []
    for s, e, g in interp_labels(name):
        k = int(np.floor(p * len(g)))
        if k == 0:
            continue
        for t in range(s, min(e + 1, len(dim_scores))):
            top = np.argsort(-dim_scores[t])[:k]
            hits.append(len(set(top) & set(g)) / len(g))
    return hits


THRS = {'percentile': lambda v, s, y: thr_percentile(v),
        'pot': lambda v, s, y: thr_pot(v),
        'oracle_f1': lambda v, s, y: thr_oracle_best_f1(s, y),
        'oracle_pa': lambda v, s, y: thr_oracle_pa(s, y)}

results, per_machine, diag, runtime = {}, {}, {}, {}
for mdir in sorted(glob.glob(f'{ROOT}/*')):
    method = os.path.basename(mdir)
    for sdir in sorted(glob.glob(f'{mdir}/seed*')):
        seed = os.path.basename(sdir)
        files = sorted(glob.glob(f'{sdir}/*.npz'))
        if len(files) < len(MACHINES):
            print('incomplete', method, seed, len(files)); continue
        rows = {t: [] for t in THRS}
        h100, h150, secs = [], [], 0.0
        for f in files:
            name = os.path.basename(f)[:-4]
            z = np.load(f)
            v, s, y = z['val'].astype(float), z['test'].astype(float), z['y']
            secs += float(z['sec'])
            for t, fn in THRS.items():
                r = evaluate(s, y, fn(v, s, y)); r['machine'] = name
                rows[t].append(r)
            if z['dim'].size:
                h100 += hitrate(z['dim'].astype(float), name, 1.0)
                h150 += hitrate(z['dim'].astype(float), name, 1.5)
        for t in THRS:
            results.setdefault(method, {}).setdefault(t, {})[seed] = aggregate(rows[t])
            per_machine.setdefault(method, {}).setdefault(t, {})[seed] = {r['machine']: r['F1'] for r in rows[t]}
        if h100:
            diag.setdefault(method, {})[seed] = dict(HitRate100=float(np.mean(h100)), HitRate150=float(np.mean(h150)))
        runtime.setdefault(method, {})[seed] = secs
        print('done', method, seed, flush=True)

os.makedirs(f'{BASE}/results', exist_ok=True)
json.dump(dict(results=results, per_machine=per_machine, diag=diag, runtime=runtime),
          open(f'{BASE}/results/results.json', 'w'), indent=1)
