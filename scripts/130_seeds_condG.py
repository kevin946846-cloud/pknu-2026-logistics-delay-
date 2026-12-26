"""E28-1·2 → results/followup/e28_<data>.csv. 사용: OMP_NUM_THREADS=1 python scripts/130_seeds_condG.py <data>"""
import glob, importlib.util, sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score as A
s = importlib.util.spec_from_file_location("s98", Path(__file__).parent / "98_full_decomp.py"); F = importlib.util.module_from_spec(s); s.loader.exec_module(F)
h, name, out, _mk = F.h, sys.argv[1], [], F.h.lgbm; NS = 4 if name.startswith("olist") else 2; KEY = dict(boston="type", boston2023="type", meituan="da", olist2017="customer_region", olist2018="customer_region", lade="dow")[name]
class WFit:
    def __init__(self, w): self.w, self.m = w, _mk()
    def fit(self, P, y): self.m.fit(P, y, sample_weight=self.w[np.cumsum(P["k"].to_numpy() == 0) - 1]); return self
    def __getattr__(self, k): return getattr(self.__dict__["m"], k)
def condG(C, win, t, key):
    G = np.zeros(len(C)); key = np.asarray(key.astype(str)); ag = np.sort(C[win]); f = lambda a, x: 1 - np.searchsorted(a, x, side="left") / len(a)
    G[win] = f(ag, t[win])
    for v in np.unique(key[win]):
        i = win & (key == v)
        if i.sum() >= 200: G[i] = f(np.sort(C[i]), t[i])
    return G
def one(tau, y, S, C, win, t, key, fitp):
    r = dict(data=name, tau=tau)
    for sd in range(1, NS + 1):
        for nm, m in S.items(): r[f"{nm}{sd}"] = A(y, fitp(m, lambda seed=0, sd=sd: _mk(sd)))
    G = condG(C, win, t, key)
    for fl in (.02, .005, .1): w = 1 / np.maximum(G, fl)[S["K"]]; p = fitp(S["K"], lambda seed=0, w=w: WFit(w)); r[f"Kc{fl}"] = A(y, p); r[f"lvl{fl}"] = p.mean() / y.mean()
    out.append(r); pd.DataFrame(out).to_csv(f"results/followup/e28_{name}.csv", index=False); print(tau, round(r["W1"], 3), round(r["K1"], 3), round(r["Kc0.02"], 3), flush=True)
if name == "lade":
    L = F._load("l46", "46_lade_deadline_hazard.py"); lade = L.lade; done = pd.read_csv("results/followup/e19_lade.csv")
    for f0 in sorted(glob.glob("data/external/lade/pickup_*.parquet")):
        d = lade.load_city(f0); city = d.city.iat[0]; X = lade.features(d); lead = X["lead"].to_numpy(); T, e = d["T"].to_numpy(), d.e.to_numpy(); y = (T > e).astype(int)
        for ts in done[done.data == city].tau:
            tau = pd.Timestamp(ts); te = ((d.a >= tau) & (d.a < tau + pd.Timedelta(hours=lade.TEST_H))).to_numpy(); C = (tau - d.a).dt.total_seconds().to_numpy() / 3600
            win = ((d.a >= tau - pd.Timedelta(hours=24)) & (d.a < tau)).to_numpy(); cl = win & (d.p <= tau).to_numpy(); dur = np.where(cl, T, C)
            def fitp(m, mk):
                L.lgbm = mk; mod = L.fit_dth(X[m], dur[m], cl[m], e[m], lead[m], rel=True); return np.exp(L.log_surv(mod, X[te], e[te], e[te], lead[te], rel=True))
            one(city + "|" + ts, y[te], dict(W=win, K=win & (cl | (e <= C)), M=win & (e <= C)), C, win, np.minimum(np.where(cl, T, np.inf), e), X[KEY], fitp)
else:
    if name == "olist2018":
        sys.path.insert(0, str(F.ROOT)); from src import config
        gen = list(F.olist2018()); from src.external import build_competition_format, load_tables
        AP = build_competition_format(load_tables(), start="2018-01-01", end="2018-09-03").sort_values("order_purchase_timestamp").reset_index(drop=True)[config.DECISION_COL["A"]]
    elif name == "olist2017": gen = list(F.olist2017())
    elif name == "meituan": gen = [g for i, g in enumerate(F.meituan()) if i % 2 == 0]
    else:
        want = pd.date_range("2018-07-01" if name == "boston" else "2023-07-01", "2022-12-01" if name == "boston" else "2025-12-01", freq="3MS"); want = {t.date().isoformat() for t in want}; gen = ((t, g) for t, g in F.city311(name) if t in want)
    for tau, go in gen:
        X, dur, cl, e, win, C, te, y, B, MX, *km = go(); yt = y[te]
        if min(yt.sum(), (1 - yt).sum()) < 5: continue
        if km: K, M = km; C = (pd.Timestamp(tau) - AP).dt.total_seconds().to_numpy() / 86400
        else: K, M = win & (cl | (e <= C)), win & (e <= C)
        def fitp(m, mk):
            h.lgbm = mk; mod, _ = h.fit_dth(X[m].reset_index(drop=True), dur[m], cl[m], e[m], B, MX); p = h.late_prob(mod, X[te], e[te], B, MX); h.lgbm = _mk; return p
        one(str(tau), yt, dict(W=win, K=K, M=M), C, win, np.minimum(np.where(cl, dur, np.inf), e), X[KEY], fitp)
