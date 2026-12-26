"""E29b(docs/plan_E29_bin_cap.md): 지연·정시 5건 미만으로 뺐던 판단 시점(각 1~4건)을 원래 설정으로 학습한다.
사용: OMP_NUM_THREADS=1 python scripts/135_exclusion.py {olist2018|lade}   출력: outputs/e29b/<data>__<tau>.parquet"""
import glob, importlib.util, sys, time
from pathlib import Path
import numpy as np, pandas as pd
s = importlib.util.spec_from_file_location("s98", Path(__file__).parent / "98_full_decomp.py"); F = importlib.util.module_from_spec(s); s.loader.exec_module(F)
DST = F.OUT / "e29b"; DST.mkdir(parents=True, exist_ok=True)
need = lambda yt: 1 <= min(yt.sum(), (1 - yt).sum()) < 5
if sys.argv[1] == "olist2018":
    for tau, go in F.olist2018():
        X, dur, cl, e, win, _, te, y, _, cap, K, M = go(); f = DST / f"olist2018__{tau}.parquet"
        if f.exists() or not need(y[te]): continue
        r = {"data": "olist2018", "tau": tau, "y": y[te].astype(int), "e": e[te]}
        for nm, q in (("W", win), ("K", K), ("M", M), ("D", cl)):
            m, _ = F.h.fit_dth(X[q].reset_index(drop=True), dur[q], cl[q], e[q], 1.0, cap); r[nm] = F.h.late_prob(m, X[te], e[te], 1.0, cap)
        pd.DataFrame(r).to_parquet(f, index=False); print("olist2018", tau, int(y[te].sum()), flush=True)
else:
    L = F._load("l46", "46_lade_deadline_hazard.py"); L.lgbm = lambda seed=0: F.h.lgbm(seed); lade = L.lade
    for f0 in sorted(glob.glob(str(F.ROOT / "data/external/lade/pickup_*.parquet"))):
        d = lade.load_city(f0); X = lade.features(d); T, e, lead = d["T"].to_numpy(), d.e.to_numpy(), X["lead"].to_numpy(); y = (T > e).astype(int); city = d.city.iat[0]
        for day in pd.date_range("2022-05-16", "2022-10-30", freq="2D"):
            tau = day + pd.Timedelta(hours=12); f = DST / f"lade__{city}_{tau.date()}.parquet"
            te = ((d.a >= tau) & (d.a < tau + pd.Timedelta(hours=lade.TEST_H))).to_numpy()
            if f.exists() or not need(y[te]): continue
            t0 = time.time(); C = (tau - d.a).dt.total_seconds().to_numpy() / 3600; win = ((d.a >= tau - pd.Timedelta(hours=24)) & (d.a < tau)).to_numpy(); cl = win & (d.p <= tau).to_numpy(); dur = np.where(cl, T, C)
            sets = (("W", win), ("K", win & (cl | (e <= C))), ("M", win & (e <= C)), ("D", cl))
            if min(q.sum() for _, q in sets) < 100: print("lade", city, tau.date(), "too few training cases", flush=True); continue
            r = {"data": "lade_" + city, "tau": str(tau), "y": y[te], "e": e[te]}
            for nm, q in sets:
                m = L.fit_dth(X[q], dur[q], cl[q], e[q], lead[q], rel=True); r[nm] = np.exp(L.log_surv(m, X[te], e[te], e[te], lead[te], rel=True))
            pd.DataFrame(r).to_parquet(f, index=False); print("lade", city, tau.date(), int(y[te].sum()), f"{time.time() - t0:.0f}s", flush=True)
