"""Figures and summary tables from results.json (static PNGs for report and slides)."""
import json, sys, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(__file__))
from common import load_machine, thr_pot

BASE = os.environ.get('SG_DIR', os.path.dirname(os.path.abspath(__file__)))
R = json.load(open(f'{BASE}/results/results.json'))
OUT = f'{BASE}/figures'
os.makedirs(OUT, exist_ok=True)
NAMES = {'random': 'Random\n(sanity)', 'seasonal_mad': 'Seasonal\nMAD', 'iforest': 'Isolation\nForest',
         'usad': 'USAD\n(light)', 'usad_paper': 'USAD\n(paper arch.)', 'tranad': 'TranAD'}
ORDER = ['random', 'seasonal_mad', 'iforest', 'usad', 'usad_paper', 'tranad']
S1, S2, GRAY, INK, INK2, GRID = '#257de0', '#f47230', '#9c9c9c', '#191919', '#666666', '#e6e6e6'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11, 'axes.edgecolor': '#bbbbbb',
                     'axes.labelcolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2, 'axes.spines.top': False,
                     'axes.spines.right': False})


def stat(method, thr, key):
    vals = [v[key] for v in R['results'][method][thr].values()]
    # sample standard deviation over seeds (ddof=1); 0 when only one seed exists
    sd = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
    return float(np.mean(vals)), sd, len(vals)


# ---------- summary table ----------
rows = []
for m in ORDER:
    for t in ['percentile', 'pot', 'oracle_f1', 'oracle_pa']:
        d = {k: stat(m, t, k) for k in ['P', 'R', 'F1', 'F1_PA', 'AP', 'event_recall', 'event_precision',
                                         'FA_per_machine_day', 'median_delay_min']}
        rows.append(dict(method=m, thr=t, **{k: v[0] for k, v in d.items()}, **{k + '_sd': v[1] for k, v in d.items()},
                         seeds=d['F1'][2]))
json.dump(rows, open(f'{BASE}/results/summary.json', 'w'), indent=1)
for r in rows:
    print(f"{r['method']:13s} {r['thr']:10s} P={r['P']:.3f} R={r['R']:.3f} F1={r['F1']:.3f}±{r['F1_sd']:.3f} "
          f"F1PA={r['F1_PA']:.3f} AP={r['AP']:.3f} evR={r['event_recall']:.2f} evP={r['event_precision']:.2f} "
          f"FA/d={r['FA_per_machine_day']:.2f} delay={r['median_delay_min']:.0f} n={r['seeds']}")
print('diag', json.dumps(R['diag']))
print('runtime', json.dumps(R['runtime']))

# ---------- Fig 1: strict F1 (POT, label-free) vs literature-style F1-PA (oracle) ----------
fig, ax = plt.subplots(figsize=(9.6, 4.4), dpi=200)
x = np.arange(len(ORDER)); w = 0.36
a = [stat(m, 'pot', 'F1') for m in ORDER]
b = [stat(m, 'oracle_pa', 'F1_PA') for m in ORDER]
ax.bar(x - w / 2 - 0.01, [v[0] for v in a], w, yerr=[v[1] for v in a], color=S1, label='Strict: F1 without point-adjust, label-free POT threshold',
       capsize=3, error_kw=dict(ecolor=INK2, lw=1))
ax.bar(x + w / 2 + 0.01, [v[0] for v in b], w, yerr=[v[1] for v in b], color=S2, label='Literature-style: F1 with point-adjust, best threshold on test labels',
       capsize=3, error_kw=dict(ecolor=INK2, lw=1))
for i, (va, vb) in enumerate(zip(a, b)):
    ax.text(i - w / 2, va[0] + va[1] + 0.02, f'{va[0]:.2f}', ha='center', fontsize=9.5, color=INK)
    ax.text(i + w / 2, vb[0] + vb[1] + 0.02, f'{vb[0]:.2f}', ha='center', fontsize=9.5, color=INK)
ax.set_xticks(x); ax.set_xticklabels([NAMES[m] for m in ORDER])
ax.set_ylim(0, 1.0); ax.set_ylabel('F1 on SMD test set (28 machines)')
ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True)
ax.legend(loc='lower left', bbox_to_anchor=(0, 1.0), frameon=False, fontsize=9.5, ncol=1)
fig.tight_layout(); fig.savefig(f'{OUT}/fig_f1_strict_vs_pa.png'); plt.close(fig)

# ---------- Fig 2: per-machine strict F1 (POT), averaged over seeds ----------
fig, ax = plt.subplots(figsize=(9.6, 3.8), dpi=200)
rng = np.random.default_rng(0)
meds = []
for i, m in enumerate(ORDER):
    pm = R['per_machine'][m]['pot']
    vals = np.mean([list(v.values()) for v in pm.values()], 0)
    ax.scatter(i + rng.uniform(-0.15, 0.15, len(vals)), vals, s=26, color=S1 if m != 'random' else GRAY,
               edgecolor='white', linewidth=0.8, zorder=3)
    med = np.median(vals); meds.append(med)
    ax.plot([i - 0.25, i + 0.25], [med, med], color=INK, lw=2, zorder=4)
ax.set_xticks(range(len(ORDER))); ax.set_xticklabels([NAMES[m] + f'\nmedian {md:.2f}' for m, md in zip(ORDER, meds)])
ax.set_ylabel('Strict F1 per machine'); ax.set_ylim(-0.03, 1.0)
ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True)
fig.tight_layout(); fig.savefig(f'{OUT}/fig_per_machine.png'); plt.close(fig)

# ---------- Fig 3: example machine timeline ----------
name = 'machine-1-1'
tr, va, te, y = load_machine(name)
z = np.load(f'{BASE}/scores/tranad/seed0/{name}.npz')
zi = np.load(f'{BASE}/scores/iforest/seed0/{name}.npz')
s0, s1 = 15000, 21000
t = np.arange(s0, s1) / 1440
fig, axs = plt.subplots(3, 1, figsize=(8.6, 5.0), dpi=200, sharex=True)
segs = np.diff(np.concatenate([[0], y[s0:s1], [0]]))
st, en = np.where(segs == 1)[0], np.where(segs == -1)[0]
for axx in axs:
    for a_, b_ in zip(st, en):
        axx.axvspan((s0 + a_) / 1440, (s0 + b_) / 1440, color='#f8d7c4', lw=0)
axs[0].plot(t, te[s0:s1, 0], color=INK2, lw=0.8); axs[0].set_ylabel('metric 1\n(scaled)')
for axx, sc, lab in [(axs[1], zi, 'Isolation Forest'), (axs[2], z, 'TranAD')]:
    thr = thr_pot(sc['val'].astype(float))
    axx.plot(t, sc['test'][s0:s1], color=S1, lw=0.9)
    axx.axhline(thr, color=INK, lw=1, ls='--')
    axx.set_ylabel(f'{lab}\nscore')
    axx.text(t[-1], thr, ' POT threshold', va='bottom', ha='right', fontsize=8.5, color=INK)
axs[2].set_yscale('log'); axs[1].set_yscale('linear')
axs[2].set_xlabel('Test time (days) - machine-1-1; shaded = labelled incident')
fig.tight_layout(); fig.savefig(f'{OUT}/fig_timeline.png'); plt.close(fig)
print('figs ok')
