"""E32(docs/plan_E32_small_trees.md). 사용: OMP_NUM_THREADS=1 python scripts/143_small_trees.py <data> ; 출력: results/followup/e32_<data>.csv, 건별 예측 outputs/e32/"""
import importlib.util, re, sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score as A
s = importlib.util.spec_from_file_location("s98", Path(__file__).parent / "98_full_decomp.py"); F = importlib.util.module_from_spec(s); s.loader.exec_module(F)
h, name, out = F.h, sys.argv[1], []; _mk = h.lgbm; 
class WFit:
    def __init__(self, w, mk): self.w, self.m = w, mk()
    def fit(self, P, y): self.m.fit(P, y, sample_weight=self.w[np.cumsum(P["k"].to_numpy() == 0) - 1]); return self
    def __getattr__(self, k): return getattr(self.__dict__["m"], k)
want = set(pd.read_csv(f"results/followup/e20_{name}.csv").tau.astype(str)); gen = F.city311(name) if name in ("boston", "boston2023", "philly") else getattr(F, name)()
if name == "olist2018":
    sys.path.insert(0, "."); from src import config; from src.external import build_competition_format, load_tables
    AP = build_competition_format(load_tables(), start="2018-01-01", end="2018-09-03").sort_values("order_purchase_timestamp").reset_index(drop=True)[config.DECISION_COL["A"]]
for tau, go in gen:
    if str(tau) not in want: continue
    X, dur, cl, e, win, C, te, y, BIN, MAXB, *km = go(); yt = y[te]
    if min(yt.sum(), (1 - yt).sum()) < 5: continue
    if km: C = (pd.Timestamp(tau) - AP).dt.total_seconds().to_numpy() / 86400; K, M = km
    else: K, M = win & (cl | (e <= C)), win & (e <= C)
    lab = np.where(cl, dur > e, True).astype(int)  # 표본 안에서 판단 시점에 아는 라벨
    age = np.sort(C[win]); w = (1 / np.maximum(1 - np.searchsorted(age, np.minimum(np.where(cl, dur, np.inf), e), side="left") / len(age), .02))[K]
    r = {"data": name, "tau": str(tau), "late": yt.mean()}; P = {"y": yt, "e": e[te]}
    for nm, S, ww in (("W", win, None), ("K", K, None), ("Kw", K, w), ("M", M, None)):
        rows = int(np.minimum(np.ceil(np.maximum(dur[S], 1e-6) / BIN), MAXB).sum()); mk = lambda seed=0, rows=rows: _mk(seed).set_params(num_leaves=7, min_child_samples=min(500, max(20, rows // 50)))
        h.lgbm = mk if ww is None else (lambda seed=0, ww=ww, mk=mk: WFit(ww, mk))
        m, _ = h.fit_dth(X[S].reset_index(drop=True), dur[S], cl[S], e[S], BIN, MAXB); P[nm] = h.late_prob(m, X[te], e[te], BIN, MAXB)
    for nm, S, ww in (("cK", K, None), ("cKw", K, w), ("cM", M, None)):
        c = _mk(); c.fit(X[S], lab[S], sample_weight=ww); P[nm] = c.predict_proba(X[te])[:, 1]
    for k in ("W", "K", "Kw", "M", "cK", "cKw", "cM"): r["auc_" + k] = A(yt, P[k]); r["lvl_" + k] = P[k].mean() / yt.mean(); r["br_" + k] = ((P[k] - yt) ** 2).mean()
    Path("outputs/e32").mkdir(exist_ok=True); pd.DataFrame(P).to_parquet(f"outputs/e32/{name}__{re.sub('[^0-9A-Za-z-]', '_', str(tau))}.parquet", index=False)
    h.lgbm = _mk; out.append(r); pd.DataFrame(out).to_csv(f"results/followup/e32_{name}.csv", index=False); print(tau, {k: round(v, 3) for k, v in r.items() if k[:3] == "auc"}, flush=True)
