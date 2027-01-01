"""E30(docs/plan_E30_censored_bin.md): 중도절단 구간의 처리. 사용: OMP_NUM_THREADS=1 python scripts/138_censored_bin.py {meituan|olist2018}
출력: outputs/e30/<data>__<tau>.parquet (y, e, <피처>_<처리>)"""
import importlib.util, re, sys, time
from pathlib import Path
import numpy as np, pandas as pd
s = importlib.util.spec_from_file_location("s98", Path(__file__).parent / "98_full_decomp.py"); F = importlib.util.module_from_spec(s); s.loader.exec_module(F)
DST = F.OUT / "e30"; DST.mkdir(parents=True, exist_ok=True); name = sys.argv[1]


def fit(X, dur, event, e, BIN, MAXB, frac):
    """57번 fit_dth 와 같고, frac 이면 중도절단된 건의 마지막 구간 행에 관찰한 비율을 가중치로 준다."""
    nb = np.minimum(np.ceil(np.maximum(dur, 1e-6) / BIN).astype(int), MAXB); rep = np.repeat(np.arange(len(dur)), nb); k = np.concatenate([np.arange(n) for n in nb])
    last = np.cumsum(nb) - 1; y = np.zeros(len(rep), dtype=int); y[last] = (event & (dur <= MAXB * BIN)).astype(int); P = X.iloc[rep].reset_index(drop=True); P["k"] = k; P["to_deadline"] = e[rep] - k * BIN; m = F.h.lgbm()
    if not frac: return m.fit(P, y)
    w = np.ones(len(rep)); c = ~event & (dur <= MAXB * BIN); w[last[c]] = np.clip(dur[c] / BIN - (nb[c] - 1), 1e-6, 1); return m.fit(P, y, sample_weight=w)


want = set(pd.read_csv("results/followup/e19_meituan.csv").tau.astype(str)) if name == "meituan" else None
for tau, go in (F.meituan() if name == "meituan" else F.olist2018()):
    f = DST / f"{name}__{re.sub('[^0-9A-Za-z-]', '_', tau)}.parquet"
    if f.exists() or (want and tau not in want): continue
    t0 = time.time(); X, dur, cl, e, win, _, te, y, BIN, MAXB, *_ = go(); yt = y[te]
    if min(yt.sum(), (1 - yt).sum()) < 5: continue
    r = {"data": name, "tau": tau, "y": yt.astype(int), "e": e[te]}
    for lab, Z in (("all", X),) + ((("drop", X.drop(columns=["load30", "weekend"])),) if name == "meituan" else ()):
        for fr in (False, True):
            m = fit(Z[win].reset_index(drop=True), dur[win], cl[win], e[win], BIN, MAXB, fr); r[f"{lab}_{'frac' if fr else 'full'}"] = F.h.late_prob(m, Z[te], e[te], BIN, MAXB)
    pd.DataFrame(r).to_parquet(f, index=False); print(name, tau, f"{time.time() - t0:.0f}s", flush=True)
