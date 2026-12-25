"""E17a 정리 5 통제 검증(docs/plan_E17_theory_check.md). 출력: results/followup/e17_theory_check.csv"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import norm
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "results/followup/e17_theory_check.csv"
s = importlib.util.spec_from_file_location("h57", HERE / "57_deadline_hazard_all.py")
h = importlib.util.module_from_spec(s)
s.loader.exec_module(h)
W, BIN, SIG = 60.0, 2.0, 0.45
MAXB = int(W / BIN)
NT = 20000


def draw(n, rho, rng):
    x = rng.standard_normal((n, 5))
    e = np.clip(rho * W * np.exp(0.25 * rng.standard_normal(n)), 0.05 * W, 0.95 * W)
    return x, e, 0.5 * x[:, 0] + 0.3 * x[:, 1]


def frame(x, e):
    X = pd.DataFrame(x, columns=[f"x{i}" for i in range(5)])
    X["log_e"] = np.log(e)
    return X


def theory(loc, e):
    """건별 정리 5 의 값(수치 적분). G(t) = 1 - t/W."""
    g = np.linspace(0, W, 1201)[1:] - W / 2400
    dt = W / 1200
    out = {k: np.zeros(len(e)) for k in "WKMD"}
    for i in range(0, len(e), 2000):
        l, ee = loc[i:i + 2000, None], e[i:i + 2000, None]
        f = norm.pdf((np.log(g) - l) / SIG) / (SIG * g)
        G = 1 - g / W
        S = 1 - norm.cdf((np.log(ee[:, 0]) - l[:, 0]) / SIG)
        a = (f * G * (g < ee)).sum(1) * dt
        b = (f * G * (g >= ee)).sum(1) * dt
        Ge = 1 - ee[:, 0] / W
        out["W"][i:i + 2000] = out["M"][i:i + 2000] = S
        out["K"][i:i + 2000] = Ge * S / (a + Ge * S)
        out["D"][i:i + 2000] = b / (a + b)
    return out


def main():
    rows = []
    for rho in (0.15, 0.4, 0.7):
        rg = np.random.default_rng(1)
        _, e0, l0 = draw(200000, rho, rg)
        lm = brentq(lambda a: (1 - norm.cdf((np.log(e0) - a - l0) / SIG)).mean() - 0.2, -3, 6)
        for drift in (0.0, 0.3):
            for n in (2000, 8000, 32000):
                for seed in range(10):
                    rng = np.random.default_rng([seed, n, int(rho * 100), int(drift * 10)])
                    x, e, l = draw(n, rho, rng)
                    C = rng.uniform(0, W, n)
                    T = np.exp(lm + l + drift * (1 - C / W) - drift + SIG * rng.standard_normal(n))
                    xt, et, lt = draw(NT, rho, rng)
                    loc = lm + lt
                    pt = 1 - norm.cdf((np.log(et) - loc) / SIG)
                    yt = (rng.uniform(size=NT) < pt).astype(int)
                    th = theory(loc, et) if seed == 0 else None
                    cl = T <= C
                    dur = np.where(cl, T, C).clip(min=1e-3)
                    X, Xt = frame(x, e), frame(xt, et)
                    for nm, m in (("W", np.ones(n, bool)), ("K", cl | (e <= C)), ("M", e <= C), ("D", cl)):
                        mod, _ = h.fit_dth(X[m].reset_index(drop=True), dur[m], cl[m], e[m], BIN, MAXB)
                        p = h.late_prob(mod, Xt, et, BIN, MAXB)
                        rows.append(dict(rho=rho, drift=drift, n=n, seed=seed, sample=nm, n_used=int(m.sum()), late=pt.mean(),
                                         pred=p.mean(), pcoc=p.mean() / pt.mean(), auc=roc_auc_score(yt, p),
                                         auc_oracle=roc_auc_score(yt, pt), theory=th[nm].mean() if th else np.nan))
                    pd.DataFrame(rows).to_csv(OUT, index=False)
                print(rho, drift, n, flush=True)


if __name__ == "__main__":
    main()
