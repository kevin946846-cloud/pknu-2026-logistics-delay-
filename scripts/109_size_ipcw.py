"""E20(docs/plan_E20_size_ipcw.md). 사용: OMP_NUM_THREADS=1 python scripts/109_size_ipcw.py <data> ; 출력: results/followup/e20_<data>.csv"""
import glob, importlib.util, sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score as A
s = importlib.util.spec_from_file_location("s98", Path(__file__).parent / "98_full_decomp.py"); F = importlib.util.module_from_spec(s); s.loader.exec_module(F)
h, name, out = F.h, sys.argv[1], []
_mk = h.lgbm
class WFit:  # 건별 가중을 person-period 행으로 늘려 같은 적합 함수에 넣는다
    def __init__(self, w): self.w, self.m = w, _mk()
    def fit(self, P, y):
        self.m.fit(P, y, sample_weight=self.w[np.cumsum(P["k"].to_numpy() == 0) - 1]); return self
    def __getattr__(self, k): return getattr(self.__dict__["m"], k)
def rec(tau, y, p):
    out.append({"data": name, "tau": tau, **{"auc_" + k: A(y, v) for k, v in p.items()}, **{"lvl_" + k: v.mean() / y.mean() for k, v in p.items()}})
    pd.DataFrame(out).to_csv(f"results/followup/e20_{name}.csv", index=False); print(tau, {k: round(A(y, v), 3) for k, v in p.items()}, flush=True)
def weight(C, win, t):
    age = np.sort(C[win]); return 1 / np.maximum(1 - np.searchsorted(age, t, side="left") / len(age), .02)
rng = np.random.default_rng(20261226)
if name == "lade":
    L = F._load("l46", "46_lade_deadline_hazard.py"); lade = L.lade; done = pd.read_csv("results/followup/e19_lade.csv")
    for f0 in sorted(glob.glob("data/external/lade/pickup_*.parquet")):
        d = lade.load_city(f0); city = d.city.iat[0]; X = lade.features(d); lead = X["lead"].to_numpy(); T, e = d["T"].to_numpy(), d.e.to_numpy(); y = (T > e).astype(int)
        for ts in done[done.data == city].tau:
            tau = pd.Timestamp(ts); te = ((d.a >= tau) & (d.a < tau + pd.Timedelta(hours=lade.TEST_H))).to_numpy()
            C = (tau - d.a).dt.total_seconds().to_numpy() / 3600; win = ((d.a >= tau - pd.Timedelta(hours=24)) & (d.a < tau)).to_numpy()
            cl = win & (d.p <= tau).to_numpy(); dur = np.where(cl, T, C); K = win & (cl | (e <= C)); nM = int((win & (e <= C)).sum()); p = {}
            sub = np.zeros(len(d), bool); sub[rng.choice(np.flatnonzero(win), nM, replace=False)] = True
            for nm, s_, w in (("Ws", sub, None), ("Kw", K, weight(C, win, np.minimum(np.where(cl, T, np.inf), e))[K])):
                L.lgbm = (lambda seed=0: h.lgbm(seed)) if w is None else (lambda seed=0, w=w: WFit(w))
                m = L.fit_dth(X[s_], dur[s_], cl[s_], e[s_], lead[s_], rel=True); p[nm] = np.exp(L.log_surv(m, X[te], e[te], e[te], lead[te], rel=True))
            rec(city + "|" + ts, y[te], p)
else:
    if name == "meituan": gen = [g for i, g in enumerate(F.meituan()) if i % 2 == 0]
    elif name == "olist2017": gen = list(F.olist2017())
    elif name == "olist2018":
        gen = list(F.olist2018())
        from src import config
        from src.external import build_competition_format, load_tables
        _d = build_competition_format(load_tables(), start="2018-01-01", end="2018-09-03").sort_values("order_purchase_timestamp").reset_index(drop=True); AP = _d[config.DECISION_COL["A"]]
    elif name == "philly": want = {t.date().isoformat() for t in pd.date_range("2022-07-04", "2025-12-22", freq="12W-MON")}; gen = ((t, g) for t, g in F.city311(name) if t in want)
    else:
        want = pd.date_range("2018-07-01" if name == "boston" else "2023-07-01", "2022-12-01" if name == "boston" else "2025-12-01", freq="3MS"); want = {t.date().isoformat() for t in want}
        gen = ((t, g) for t, g in F.city311(name) if t in want)
    for tau, go in gen:
        X, dur, cl, e, win, C, te, y, BIN, MAXB, *km = go()
        if km: K, nM = km[0], int(km[1].sum()); C = (pd.Timestamp(tau) - AP).dt.total_seconds().to_numpy() / 86400
        else: K = win & (cl | (e <= C)); nM = int((win & (e <= C)).sum())
        p = {}; sub = np.zeros(len(e), bool); sub[rng.choice(np.flatnonzero(win), nM, replace=False)] = True
        w = weight(C, win, np.minimum(np.where(cl, dur, np.inf), e))[K]
        jobs = [("Ws", sub, None, X), ("Kw", K, w, X)]
        if name not in ("olist2017", "olist2018"):
            Z = X.copy(); Z["clock"] = -C; jobs.append(("Kz", K, None, Z))
        for nm, s_, ww, V in jobs:
            h.lgbm = _mk if ww is None else (lambda seed=0, ww=ww: WFit(ww))
            m, _ = h.fit_dth(V[s_].reset_index(drop=True), dur[s_], cl[s_], e[s_], BIN, MAXB); p[nm] = h.late_prob(m, V[te], e[te], BIN, MAXB)
        h.lgbm = _mk; rec(str(tau), y[te], p)
