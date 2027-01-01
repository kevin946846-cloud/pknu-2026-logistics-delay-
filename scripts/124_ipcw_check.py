"""E25(docs/plan_E24_26.md) → results/followup/e25_ipcw.csv"""
import importlib.util
from pathlib import Path
import numpy as np, pandas as pd
from scipy.optimize import brentq
from scipy.stats import norm, t as tdist
from sklearn.metrics import roc_auc_score as A
s = importlib.util.spec_from_file_location("s99", Path(__file__).parent / "99_theory_check.py"); S = importlib.util.module_from_spec(s); s.loader.exec_module(S)
h, W, BIN, SIG, MAXB, N, NT, mk = S.h, S.W, S.BIN, S.SIG, S.MAXB, 8000, 5000, S.h.lgbm
def draw(n, long, rng):
    x = rng.standard_normal((n, 5)); e = np.maximum(.4 * W * np.exp((.6 if long else .25) * rng.standard_normal(n)), .05 * W)
    return x, (e if long else np.minimum(e, .95 * W)), .5 * x[:, 0] + .3 * x[:, 1]
class WFit:
    def __init__(self, w): self.w, self.m = w, mk()
    def fit(self, P, y): self.m.fit(P, y, sample_weight=self.w[np.cumsum(P["k"].to_numpy() == 0) - 1]); return self
    def __getattr__(self, k): return getattr(self.__dict__["m"], k)
rows = []; _, e0, l0 = draw(200000, False, np.random.default_rng(1)); lm = brentq(lambda a: (1 - norm.cdf((np.log(e0) - a - l0) / SIG)).mean() - .2, -3, 6)
for N in (8000, 32000, 96000):
    for seed in range(6):
        rng = np.random.default_rng([25, seed]); x, e, l = draw(N, False, rng); C = rng.uniform(0, W, N); T = np.exp(lm + l + SIG * rng.standard_normal(N)); xt, et, lt = draw(NT, False, rng); pt = 1 - norm.cdf((np.log(et) - lm - lt) / SIG)
        cl = T <= C; dur = np.where(cl, T, C).clip(min=1e-3); X, Xt = S.frame(x, e), S.frame(xt, et); K = cl | (e <= C); w = 1 / np.maximum(1 - np.minimum(np.where(cl, T, np.inf), e) / W, .02)
        for nm, m, ww in (("Past", e <= C, None), ("Settled", K, None), ("SettledW", K, w[K])):
            h.lgbm = mk if ww is None else (lambda seed=0, ww=ww: WFit(ww)); mod, _ = h.fit_dth(X[m].reset_index(drop=True), dur[m], cl[m], e[m], BIN, MAXB); rows.append(dict(N=N, seed=seed, sample=nm, lvl=h.late_prob(mod, Xt, et, BIN, MAXB).mean() / pt.mean()))
        h.lgbm = mk
    d = pd.DataFrame(rows); d.to_csv("results/followup/e25_ipcw.csv", index=False); print(d.groupby(["N", "sample"]).lvl.mean().unstack().round(4), flush=True)
