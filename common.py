"""SystemGuard AI - data loading, thresholds and strict evaluation metrics for SMD."""
import os
import numpy as np
from scipy.stats import genpareto
from sklearn.metrics import average_precision_score

SMD = os.environ.get('SMD_DIR', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'ServerMachineDataset'))
MACHINES = sorted(f[:-4] for f in os.listdir(os.path.join(SMD, 'train')))


def load_machine(name, val_frac=0.2):
    """Return scaled train, val, test arrays and test labels for one SMD machine.
    Min-max scaling uses training statistics only (no test information)."""
    tr = np.loadtxt(os.path.join(SMD, 'train', name + '.txt'), delimiter=',')
    te = np.loadtxt(os.path.join(SMD, 'test', name + '.txt'), delimiter=',')
    y = np.loadtxt(os.path.join(SMD, 'test_label', name + '.txt')).astype(int)
    n_val = int(len(tr) * val_frac)
    fit = tr[:-n_val]
    lo, hi = fit.min(0), fit.max(0)
    rng = np.where(hi - lo > 1e-8, hi - lo, 1.0)
    sc = lambda a: (a - lo) / rng
    return sc(tr[:-n_val]), sc(tr[-n_val:]), sc(te), y


# ---------------- thresholds (label-free) ----------------
def thr_percentile(val_scores, q=0.995):
    return float(np.quantile(val_scores, q))


def thr_pot(calib_scores, init_level=0.98, risk=1e-3):
    """Peaks-over-threshold (Siffer et al., KDD 2017) fitted on calibration scores only."""
    t = np.quantile(calib_scores, init_level)
    peaks = calib_scores[calib_scores > t] - t
    if len(peaks) < 10 or peaks.std() < 1e-12:
        return float(np.quantile(calib_scores, 1 - risk))
    try:
        gamma, _, sigma = genpareto.fit(peaks, floc=0)
    except Exception:
        return float(np.quantile(calib_scores, 1 - risk))
    n, nt = len(calib_scores), len(peaks)
    r = risk * n / nt
    if abs(gamma) < 1e-6:
        z = t - sigma * np.log(r)
    else:
        z = t + (sigma / gamma) * (r ** (-gamma) - 1)
    return float(max(z, t))


def thr_oracle_best_f1(scores, y, n_grid=400):
    """Best-F1 threshold chosen ON TEST LABELS, separately for each machine -
    only to show how literature numbers are inflated."""
    cands = np.unique(np.quantile(scores, np.linspace(0.5, 0.9999, n_grid)))
    best, bt = -1, cands[-1]
    for t in cands:
        p = scores > t
        tp = (p & (y == 1)).sum(); fp = (p & (y == 0)).sum(); fn = ((~p) & (y == 1)).sum()
        f = 2 * tp / max(2 * tp + fp + fn, 1)
        if f > best:
            best, bt = f, t
    return float(bt)


# ---------------- metrics ----------------
def segments(b):
    """Contiguous runs of True as (start, end_exclusive)."""
    b = np.asarray(b).astype(int)
    d = np.diff(np.concatenate([[0], b, [0]]))
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def point_adjust(pred, y):
    pred = pred.copy()
    for s, e in segments(y):
        if pred[s:e].any():
            pred[s:e] = True
    return pred


def prf(pred, y):
    tp = int((pred & (y == 1)).sum()); fp = int((pred & (y == 0)).sum()); fn = int(((~pred) & (y == 1)).sum())
    p = tp / max(tp + fp, 1); r = tp / max(tp + fn, 1)
    return p, r, (2 * p * r / max(p + r, 1e-12)), tp, fp, fn


def event_stats(pred, y, merge_gap=5):
    """Event-level counts: detected incidents, false-alarm events, detection delays (minutes)."""
    pred = pred.copy()
    segs = segments(pred)
    # merge alarms separated by fewer than merge_gap minutes into one alarm event
    merged = []
    for s, e in segs:
        if merged and s - merged[-1][1] < merge_gap:
            merged[-1] = (merged[-1][0], e)
        else:
            merged.append((s, e))
    true = segments(y)
    detected, delays = 0, []
    for s, e in true:
        hit = np.where(pred[s:e])[0]
        if len(hit):
            detected += 1
            delays.append(int(hit[0]))
    false_events = sum(1 for s, e in merged if not y[s:e].any())
    return dict(n_events=len(true), detected=detected, alarm_events=len(merged),
                false_events=false_events, delays=delays)


def evaluate(scores, y, thr):
    pred = scores > thr
    p, r, f, tp, fp, fn = prf(pred, y)
    pa = point_adjust(pred, y)
    _, _, fpa, tpa, fppa, fnpa = prf(pa, y)
    ev = event_stats(pred, y)
    return dict(P=p, R=r, F1=f, tp=tp, fp=fp, fn=fn, F1_PA=fpa, tp_pa=tpa, fp_pa=fppa, fn_pa=fnpa,
                AP=float(average_precision_score(y, scores)) if y.any() else float('nan'),
                days=len(y) / 1440.0, **ev)


def _f1(tp, fp, fn):
    return 2 * tp / max(2 * tp + fp + fn, 1)


def aggregate(rows):
    """Aggregate per-machine results over all machines.
    P/R/F1, F1_PA and event counts are micro-averaged (counts pooled over machines);
    AP is macro-averaged (mean of per-machine AP)."""
    tp = sum(r['tp'] for r in rows); fp = sum(r['fp'] for r in rows); fn = sum(r['fn'] for r in rows)
    p = tp / max(tp + fp, 1); rc = tp / max(tp + fn, 1); f = 2 * p * rc / max(p + rc, 1e-12)
    n_ev = sum(r['n_events'] for r in rows); det = sum(r['detected'] for r in rows)
    alarms = sum(r['alarm_events'] for r in rows); fe = sum(r['false_events'] for r in rows)
    ev_r = det / max(n_ev, 1); ev_p = (alarms - fe) / max(alarms, 1)
    days = sum(r['days'] for r in rows)
    delays = [d for r in rows for d in r['delays']]
    return dict(P=p, R=rc, F1=f,
                F1_PA=_f1(sum(r['tp_pa'] for r in rows), sum(r['fp_pa'] for r in rows), sum(r['fn_pa'] for r in rows)),
                AP=float(np.nanmean([r['AP'] for r in rows])),
                event_recall=ev_r, event_precision=ev_p,
                event_F1=2 * ev_r * ev_p / max(ev_r + ev_p, 1e-12),
                FA_per_machine_day=fe / days, median_delay_min=float(np.median(delays)) if delays else float('nan'),
                events=n_ev, detected=det)
