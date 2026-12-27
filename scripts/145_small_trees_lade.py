"""E32(docs/plan_E32_small_trees.md). 사용: OMP_NUM_THREADS=1 python scripts/145_small_trees_lade.py lade ; 출력: results/followup/e32_<data>.csv, 건별 예측 outputs/e32/"""
import glob, importlib.util, re, sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score as A
s = importlib.util.spec_from_file_location("s98", Path(__file__).parent / "98_full_decomp.py"); F = importlib.util.module_from_spec(s); s.loader.exec_module(F)
h, name, out = F.h, sys.argv[1], []; _mk = h.lgbm; 
class WFit:
    def __init__(self, w, mk): self.w, self.m = w, mk()
    def fit(self, P, y): self.m.fit(P, y, sample_weight=self.w[np.cumsum(P["k"].to_numpy() == 0) - 1]); return self
    def __getattr__(self, k): return getattr(self.__dict__["m"], k)
L = F._load("l46", "46_lade_deadline_hazard.py"); lade = L.lade; done = pd.read_csv("results/followup/e20_lade.csv").tau.tolist(); Path("outputs/e32").mkdir(exist_ok=True)
for f0 in sorted(glob.glob("data/external/lade/pickup_*.parquet")):
    d = lade.load_city(f0); city = d.city.iat[0]; X = lade.features(d); lead = X["lead"].to_numpy(); T, e = d["T"].to_numpy(), d.e.to_numpy(); y = (T > e).astype(int)
    for ts in [t.split("|")[1] for t in done if t.split("|")[0] == city]:
        tau = pd.Timestamp(ts); te = ((d.a >= tau) & (d.a < tau + pd.Timedelta(hours=lade.TEST_H))).to_numpy(); yt = y[te]
        C = (tau - d.a).dt.total_seconds().to_numpy() / 3600; win = ((d.a >= tau - pd.Timedelta(hours=24)) & (d.a < tau)).to_numpy(); cl = win & (d.p <= tau).to_numpy(); dur = np.where(cl, T, C); K, M = win & (cl | (e <= C)), win & (e <= C)
        lab = np.where(cl, dur > e, True).astype(int); age = np.sort(C[win]); w = (1 / np.maximum(1 - np.searchsorted(age, np.minimum(np.where(cl, dur, np.inf), e), side="left") / len(age), .02))[K]
        r = {"data": city, "tau": ts, "late": yt.mean()}; P = {"y": yt, "e": e[te]}
        for nm, S, ww in (("W", win, None), ("K", K, None), ("Kw", K, w), ("M", M, None)):
            rows = int(np.minimum(np.ceil(np.maximum(dur[S], 1e-6) / L.BIN), L.MAXB).sum()); mk = lambda seed=0, rows=rows: _mk(seed).set_params(num_leaves=7, min_child_samples=min(500, max(20, rows // 50)))
            L.lgbm = mk if ww is None else (lambda seed=0, ww=ww, mk=mk: WFit(ww, mk))
            m = L.fit_dth(X[S], dur[S], cl[S], e[S], lead[S], rel=True); P[nm] = np.exp(L.log_surv(m, X[te], e[te], e[te], lead[te], rel=True))
        for nm, S, ww in (("cK", K, None), ("cKw", K, w), ("cM", M, None)):
            c = _mk(); c.fit(X[S], lab[S], sample_weight=ww); P[nm] = c.predict_proba(X[te])[:, 1]
        for k in ("W", "K", "Kw", "M", "cK", "cKw", "cM"): r["auc_" + k] = A(yt, P[k]); r["lvl_" + k] = P[k].mean() / yt.mean(); r["br_" + k] = ((P[k] - yt) ** 2).mean()
        out.append(r); pd.DataFrame(out).to_csv("results/followup/e32_lade.csv", index=False); print(city, ts, flush=True)
