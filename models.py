"""SystemGuard AI - detectors. Every detector returns per-timestep anomaly scores
(higher = more anomalous) for validation and test, plus optional per-metric scores."""
import math
import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import IsolationForest

import os
torch.set_num_threads(int(os.environ.get("NTHREADS", "2")))


def windows(x, w):
    """Window ending at every timestep t (first rows padded by repeating row 0). Shape (n, w, d)."""
    pad = np.concatenate([np.repeat(x[:1], w - 1, 0), x], 0)
    idx = np.arange(len(x))[:, None] + np.arange(w)[None, :]
    return pad[idx]


# ---------------- classical ----------------
def random_scores(tr, va, te, seed=0):
    r = np.random.default_rng(seed)
    return r.random(len(va)), r.random(len(te)), None


def seasonal_mad(tr, va, te, period=1440, bucket=60, top=3):
    """Per metric, median and MAD for each hour-of-day bucket learned on training data.
    Score = mean of the `top` largest robust z-scores across metrics."""
    n_tr = len(tr)
    nb = period // bucket
    b_tr = (np.arange(n_tr) % period) // bucket
    med = np.zeros((nb, tr.shape[1])); mad = np.zeros((nb, tr.shape[1]))
    for b in range(nb):
        xb = tr[b_tr == b]
        med[b] = np.median(xb, 0)
        mad[b] = np.median(np.abs(xb - med[b]), 0)

    def score(x, offset):
        bk = ((offset + np.arange(len(x))) % period) // bucket
        z = np.abs(x - med[bk]) / (1.4826 * mad[bk] + 0.01)
        return np.sort(z, 1)[:, -top:].mean(1), z
    sv, _ = score(va, n_tr)
    st, zt = score(te, n_tr + len(va))
    return sv, st, zt


def iforest(tr, va, te, w=10, seed=0):
    def feats(x):
        W = windows(x, w)
        return np.concatenate([x, W.mean(1), W.std(1)], 1)
    m = IsolationForest(n_estimators=200, random_state=seed, n_jobs=1).fit(feats(tr))
    return -m.score_samples(feats(va)), -m.score_samples(feats(te)), None


# ---------------- learned: USAD (Audibert et al., KDD 2020) ----------------
class USAD(nn.Module):
    def __init__(self, n_in, n_hidden=16, n_latent=5, paper=False):
        super().__init__()
        if paper:  # original USAD code: in -> in/2 -> in/4 -> latent and mirrored decoders
            h1, h2 = n_in // 2, n_in // 4
            self.enc = nn.Sequential(nn.Linear(n_in, h1), nn.ReLU(), nn.Linear(h1, h2), nn.ReLU(),
                                     nn.Linear(h2, n_latent), nn.ReLU())
            mk = lambda: nn.Sequential(nn.Linear(n_latent, h2), nn.ReLU(), nn.Linear(h2, h1), nn.ReLU(),
                                       nn.Linear(h1, n_in), nn.Sigmoid())
        else:      # light configuration used in the TranAD code base
            self.enc = nn.Sequential(nn.Linear(n_in, n_hidden), nn.ReLU(), nn.Linear(n_hidden, n_hidden), nn.ReLU(),
                                     nn.Linear(n_hidden, n_latent), nn.ReLU())
            mk = lambda: nn.Sequential(nn.Linear(n_latent, n_hidden), nn.ReLU(), nn.Linear(n_hidden, n_hidden), nn.ReLU(),
                                       nn.Linear(n_hidden, n_in), nn.Sigmoid())
        self.dec1, self.dec2 = mk(), mk()

    def forward(self, x):
        z = self.enc(x)
        w1 = self.dec1(z); w2 = self.dec2(z); w3 = self.dec2(self.enc(w1))
        return w1, w2, w3


def usad(tr, va, te, w=5, epochs=10, bs=128, lr=1e-3, seed=0, alpha=0.5, paper=False, latent=5):
    torch.manual_seed(seed); np.random.seed(seed)
    d = tr.shape[1]
    X = torch.tensor(windows(tr, w).reshape(len(tr), -1), dtype=torch.float32)
    m = USAD(w * d, n_latent=latent, paper=paper)
    o1 = torch.optim.Adam(list(m.enc.parameters()) + list(m.dec1.parameters()), lr=lr)
    o2 = torch.optim.Adam(list(m.enc.parameters()) + list(m.dec2.parameters()), lr=lr)
    mse = nn.MSELoss()
    for ep in range(1, epochs + 1):
        perm = torch.randperm(len(X))
        for i in range(0, len(X), bs):
            x = X[perm[i:i + bs]]
            w1, w2, w3 = m(x)
            l1 = mse(w1, x) / ep + (1 - 1 / ep) * mse(w3, x)
            o1.zero_grad(); l1.backward(); o1.step()
            w1, w2, w3 = m(x)
            l2 = mse(w2, x) / ep - (1 - 1 / ep) * mse(w3, x)
            o2.zero_grad(); l2.backward(); o2.step()

    @torch.no_grad()
    def score(a):
        Xa = torch.tensor(windows(a, w).reshape(len(a), -1), dtype=torch.float32)
        w1, _, w3 = m(Xa)
        e = alpha * (w1 - Xa) ** 2 + (1 - alpha) * (w3 - Xa) ** 2
        # Deviation from the original USAD: we score only the newest timestep of each window
        # (one score per minute, aligned with the labels); the original averages over the window.
        e = e.reshape(len(a), w, d)[:, -1, :].numpy()
        return e.mean(1), e
    sv, _ = score(va); st, et = score(te)
    return sv, st, et


# ---------------- learned: TranAD (Tuli et al., PVLDB 2022) ----------------
class PosEnc(nn.Module):
    def __init__(self, d, max_len=100):
        super().__init__()
        pe = torch.zeros(max_len, d)
        pos = torch.arange(0, max_len).float().unsqueeze(1)
        div = torch.exp(torch.arange(0, d).float() * (-math.log(10000.0) / d))
        pe += torch.sin(pos * div) + torch.cos(pos * div)
        self.register_buffer('pe', pe.unsqueeze(1))
        self.drop = nn.Dropout(0.1)

    def forward(self, x):
        return self.drop(x + self.pe[:x.size(0)])


class TranAD(nn.Module):
    """Re-implementation following the paper and the authors' public code: two-phase
    self-conditioned Transformer with focus score; d_model = 2*features."""
    def __init__(self, f, w=10):
        super().__init__()
        self.f = f
        self.pos = PosEnc(2 * f, w)
        L = lambda: nn.TransformerEncoderLayer(2 * f, f, dim_feedforward=16, dropout=0.1)
        D = lambda: nn.TransformerDecoderLayer(2 * f, f, dim_feedforward=16, dropout=0.1)
        self.enc = nn.TransformerEncoder(L(), 1, enable_nested_tensor=False)
        self.dec1 = nn.TransformerDecoder(D(), 1)
        self.dec2 = nn.TransformerDecoder(D(), 1)
        self.fcn = nn.Sequential(nn.Linear(2 * f, f), nn.Sigmoid())

    def _enc(self, src, c, tgt):
        s = torch.cat((src, c), 2) * math.sqrt(self.f)
        mem = self.enc(self.pos(s))
        return tgt.repeat(1, 1, 2), mem

    def forward(self, src, tgt):
        c = torch.zeros_like(src)
        x1 = self.fcn(self.dec1(*self._enc(src, c, tgt)))
        c = (x1 - src) ** 2
        x2 = self.fcn(self.dec2(*self._enc(src, c, tgt)))
        return x1, x2


def tranad(tr, va, te, w=10, epochs=5, bs=128, lr=1e-3, seed=0):
    torch.manual_seed(seed); np.random.seed(seed)
    d = tr.shape[1]
    X = torch.tensor(windows(tr, w), dtype=torch.float32)  # (n, w, d)
    m = TranAD(d, w)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-5)
    sch = torch.optim.lr_scheduler.StepLR(opt, 5, 0.9)
    mse = nn.MSELoss()
    for ep in range(1, epochs + 1):
        m.train()
        perm = torch.randperm(len(X))
        for i in range(0, len(X), bs):
            x = X[perm[i:i + bs]].permute(1, 0, 2)  # (w, b, d)
            tgt = x[-1:]
            x1, x2 = m(x, tgt)
            # As in the authors' public code: weighted sum of phase-1 and phase-2 losses
            # (no separate min-max adversarial step).
            loss = mse(x1, tgt) / ep + (1 - 1 / ep) * mse(x2, tgt)
            opt.zero_grad(); loss.backward(); opt.step()
        sch.step()
    m.eval()

    @torch.no_grad()
    def score(a):
        Xa = torch.tensor(windows(a, w), dtype=torch.float32)
        out = []
        for i in range(0, len(Xa), 2048):
            x = Xa[i:i + 2048].permute(1, 0, 2); tgt = x[-1:]
            _, x2 = m(x, tgt)
            out.append(((x2 - tgt) ** 2)[0].numpy())
        e = np.concatenate(out)
        return e.mean(1), e
    sv, _ = score(va); st, et = score(te)
    return sv, st, et


def usad_paper(tr, va, te, seed=0):
    return usad(tr, va, te, w=5, epochs=30, seed=seed, paper=True, latent=38)


METHODS = {'usad_paper': usad_paper, 'random': random_scores, 'seasonal_mad': seasonal_mad, 'iforest': iforest, 'usad': usad, 'tranad': tranad}
