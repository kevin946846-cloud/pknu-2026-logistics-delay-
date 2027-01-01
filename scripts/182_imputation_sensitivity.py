"""E48(docs/plan_E47_simple_alternatives.md) 대입에 쓴 위험 모형을 여섯 설정으로 바꾼다. 사용: OMP_NUM_THREADS=1 python scripts/182_imputation_sensitivity.py <boston|boston2023|philly|dc|lade>
169번의 자료 처리를 그대로 부르고 학습 함수만 바꾼다. 출력: outputs/e48/<data>__<tau>.parquet (y, e, cK, cImp_h0..h5)"""
import glob, importlib.util, sys, time
from pathlib import Path
import lightgbm as lgb, numpy as np, pandas as pd
s = importlib.util.spec_from_file_location("s169", Path(__file__).parent / "169_clf_baselines.py"); B = importlib.util.module_from_spec(s); s.loader.exec_module(B)
H, F = B.H, B.F; DST = F.OUT / "e48"; DST.mkdir(exist_ok=True); STEP = dict(boston=3, boston2023=3, philly=6, dc=4, lade=5); name = sys.argv[1]
refs = sorted(glob.glob(str(F.OUT / ("e40/*.parquet" if name == "dc" else f"e33/{name}__*.parquet")))); KEEP = {Path(f).name for f in refs[::STEP[name]]}


class T1:  # num_iteration 을 고정한 모형
    def __init__(s, m, k): s.m, s.k = m, k
    def predict(s, P, **_): return s.m.predict(P, num_iteration=s.k)


def clf(X, y, w=None):
    lv, mc = H.CFG[2]; return lgb.train(dict(objective="binary", learning_rate=.05, num_leaves=lv, min_data_in_leaf=min(mc, max(20, len(y) // 50)), bagging_fraction=.8, bagging_freq=1, feature_fraction=.8, feature_pre_filter=False, seed=0, num_threads=1, verbose=-1), lgb.Dataset(X, y, weight=w, params={"feature_pre_filter": False, "verbose": -1}), 100)


def run(n_, tau, ref, X, dur, cl, e, win, C, K, M, te, y, BIN, MAXB, lead=None):
    f = DST / B.fn(n_, tau)
    if Path(ref).name not in KEEP or f.exists(): return
    t0 = time.time(); g = pd.read_parquet(ref); assert len(g) == te.sum() and (g.y.to_numpy() == y[te].astype(int)).all(); r = {"data": g.data if "data" in g else n_, "tau": g.tau, "y": g.y, "e": g.e}; lab = np.where(cl, dur > e, True).astype(float); ld = lambda q: None if lead is None else lead[q]; pe = win & ~K
    r["cK"] = clf(X[K].reset_index(drop=True), lab[K]).predict(X[te]); hs = H.fit(X[win], dur[win], cl[win], e[win], BIN, MAXB, ld(win)); XX = pd.concat([X[K], X[pe], X[pe]], ignore_index=True)
    for a in X: XX[a] = XX[a].astype(X[a].dtype)
    yy = np.r_[lab[K], np.ones(pe.sum()), np.zeros(pe.sum())]; i = 0
    for h in hs:
        for k in H.TREES:
            m = T1(h, k); q = np.exp(np.minimum(B.logS(m, X[pe], e[pe], e[pe], BIN, MAXB, ld(pe)) - B.logS(m, X[pe], e[pe], dur[pe], BIN, MAXB, ld(pe)), 0)) if pe.any() else np.zeros(0)
            r[f"cImp_h{i}"] = clf(XX, yy, np.clip(np.r_[np.ones(K.sum()), q, 1 - q], 1e-6, None)).predict(X[te]); r[f"q_h{i}"] = float(q.mean()) if len(q) else 0.; i += 1
    pd.DataFrame(r).to_parquet(f, index=False); print(n_, tau, f"{time.time() - t0:.0f}s", flush=True)


B.DST = DST; B.run = run; B.main(name)
