"""E35-A(docs/plan_E35_review.md). 고정 설정의 작업 폴더(fixed/)에서 실행한다. 원형: E21-1(docs/plan_E21_mechanism_sim.md) → results/followup/e35_sim.csv, e35_sim_summary.csv"""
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
    def fit(self, P, y, sample_weight=1.): self.m.fit(P, y, sample_weight=sample_weight * self.w[np.cumsum(P["k"].to_numpy() == 0) - 1]); return self
    def __getattr__(self, k): return getattr(self.__dict__["m"], k)
rows = []
for cond in (0., .5, 1., 1.5):
    long = True; ML = np.log(.4 * W); _, e0, l0 = draw(200000, long, np.random.default_rng(1)); l0 = l0 + cond * (np.log(e0) - ML)
    lm = brentq(lambda a: (1 - norm.cdf((np.log(e0) - a - l0) / SIG)).mean() - .2, -3, 6)
    for seed in range(12):
        rng = np.random.default_rng([21, seed]); x, e, l = draw(N, long, rng); l = l + cond * (np.log(e) - ML); C = rng.uniform(0, W, N); T = np.exp(lm + l + SIG * rng.standard_normal(N))
        xt, et, lt = draw(NT, long, rng); lt = lt + cond * (np.log(et) - ML); pt = 1 - norm.cdf((np.log(et) - lm - lt) / SIG); yt = (rng.uniform(size=NT) < pt).astype(int)
        cl = T <= C; dur = np.where(cl, T, C).clip(min=1e-3); X, Xt = S.frame(x, e), S.frame(xt, et)
        if cond in ("proxy", "clock"):
            sd = 10 if cond == "proxy" else 0; X["z"] = -C + sd * rng.standard_normal(N); Xt["z"] = sd * rng.standard_normal(NT)
        K = cl | (e <= C); w = 1 / np.maximum(1 - np.minimum(np.where(cl, T, np.inf), e) / W, .02)
        for nm, m, ww in (("W", np.ones(N, bool), None), ("M", e <= C, None), ("K", K, None), ("Kw", K, w[K])):
            h.lgbm = mk if ww is None else (lambda seed=0, ww=ww: WFit(ww))
            mod, _ = h.fit_dth(X[m].reset_index(drop=True), dur[m], cl[m], e[m], BIN, MAXB); p = h.late_prob(mod, Xt, et, BIN, MAXB)
            rows.append(dict(cond=cond, seed=seed, sample=nm, beyond=(et >= W).mean(), late_b=pt[et >= W].mean(), late_all=pt.mean(), pK_b=p[et >= W].mean(), auc=A(yt, p), lvl=p.mean() / pt.mean()))
        h.lgbm = mk
    pd.DataFrame(rows).to_csv("results/followup/e35_sim.csv", index=False); print(cond, flush=True)
d = pd.DataFrame(rows); out = []
def ti(v): v = np.asarray(v); q = tdist.ppf(.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)); return v.mean(), v.mean() - q, v.mean() + q
a0 = d[d.cond == 0].pivot(index="seed", columns="sample", values="auc")
for c, g in d.groupby("cond", sort=False):
    a, v = (g.pivot(index="seed", columns="sample", values=k) for k in ("auc", "lvl")); o = dict(cond=c, beyond=g.beyond.mean(), late_b=g.late_b.mean(), late_all=g.late_all.mean(), K_b=g[g['sample'] == 'K'].pK_b.mean(), W_b=g[g['sample'] == 'W'].pK_b.mean(), **{"auc_" + k: a[k].mean() for k in a}, **{"lvl_" + k: v[k].mean() for k in v})
    for nm, x in (("WK", a.W - a.K), ("WM", a.W - a.M), ("WKw", a.W - a.Kw), ("KwK", a.Kw - a.K), ("dWK", (a.W - a.K) - (a0.W - a0.K)), ("dlvl", (v.K - 1).abs() - (v.Kw - 1).abs())): o[nm], o[nm + "_lo"], o[nm + "_hi"] = ti(x)
    out.append(o)
r = pd.DataFrame(out); r.to_csv("results/followup/e35_sim_summary.csv", index=False); print(r.round(4).T.to_string())
