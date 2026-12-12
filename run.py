"""Run one detector on SMD machines and store scores. Usage: python run.py METHOD SEED [machines...]"""
import os, sys, time, json
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from common import MACHINES, load_machine
from models import METHODS

method, seed = sys.argv[1], int(sys.argv[2])
machines = sys.argv[3:] or MACHINES
out = os.path.join(os.environ.get('SG_DIR', os.path.dirname(os.path.abspath(__file__))), 'scores', method, f'seed{seed}')
os.makedirs(out, exist_ok=True)
for name in machines:
    f = f'{out}/{name}.npz'
    if os.path.exists(f):
        continue
    tr, va, te, y = load_machine(name)
    t0 = time.time()
    kw = {} if method == 'seasonal_mad' else {'seed': seed}
    sv, st, et = METHODS[method](tr, va, te, **kw)
    t1 = time.time()
    np.savez_compressed(f, val=sv.astype(np.float32), test=st.astype(np.float32),
                        dim=(et.astype(np.float32) if et is not None else np.zeros(0)), y=y, sec=t1 - t0)
    print(f'{method} s{seed} {name} {t1 - t0:.1f}s', flush=True)
