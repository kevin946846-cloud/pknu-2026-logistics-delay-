"""E18 학습 창 길이(docs/plan_E18_window.md). 사용: OMP_NUM_THREADS=1 python scripts/106_window_length.py {boston|boston2023|philly}
(E27-2: L=180 창에서 30일 창과 같은 건수만 뽑는다) 출력: outputs/e27/<data>__<tau>.parquet"""
import importlib.util, sys, time
from pathlib import Path
import numpy as np, pandas as pd
s = importlib.util.spec_from_file_location("s98", Path(__file__).parent / "98_full_decomp.py"); F = importlib.util.module_from_spec(s); s.loader.exec_module(F)
DST = F.OUT / "e27"; DST.mkdir(exist_ok=True)
name = sys.argv[1]; D1 = pd.Timedelta(days=1)
if name == "philly":
    o = F._load("p81", "81_philly_prereg.py"); d, a, end, H = o.load(), "requested_datetime", o.END, o.TEST_DAYS
    taus = pd.date_range("2022-07-04", "2025-12-22", freq="12W-MON", tz="UTC")
elif name == "boston":
    o = F._load("b40", "40_boston311.py"); d, a, end, H = o.load(), "open_dt", o.END, o.TEST_DAYS
    taus = pd.date_range("2018-07-01", "2022-12-01", freq="3MS")
else:
    o = F._load("b63", "63_boston2023_prereg.py"); d, a, H = o.load(), "open_dt", o.b.TEST_DAYS
    end = d.open_dt.max().normalize() + D1; taus = pd.date_range("2023-07-01", "2025-12-01", freq="3MS")
X = (o if hasattr(o, "features") else o.b).features(d)
T, e, t = d["T"].to_numpy(), d.e.to_numpy(), d[a]
Cend = (end - t).dt.total_seconds().to_numpy() / 86400
print("first record", t.min(), flush=True)
for tau in taus:
    C = (tau - t).dt.total_seconds().to_numpy() / 86400
    y = np.where(np.isfinite(T), (T > e).astype(float), np.where(Cend > e, 1.0, np.nan))
    te = ((t >= tau) & (t < tau + H * D1)).to_numpy() & np.isfinite(y)
    for L in (180,):
        f = DST / f"{name}__{tau.date()}.parquet"
        if f.exists():
            continue
        t0 = time.time(); win = ((t >= tau - L * D1) & (t < tau)).to_numpy(); n30 = int(((t >= tau - 30 * D1) & (t < tau)).sum()); ix = np.random.default_rng(int(tau.strftime("%Y%m%d"))).choice(np.flatnonzero(win), min(n30, int(win.sum())), replace=False); win = np.zeros(len(t), bool); win[ix] = True
        cl = win & np.isfinite(T) & (T <= C); dur = np.where(cl, T, C).clip(min=1e-3); mb = L if name == "philly" else min(L, 60)
        r = {"tau": str(tau.date()), "L": L, "y": y[te].astype(int), "e": e[te]}
        for nm, s in (("W", win), ("K", win & (cl | (e <= C))), ("M", win & (e <= C))):
            m, _ = F.h.fit_dth(X[s].reset_index(drop=True), dur[s], cl[s], e[s], 1.0, mb)
            r[nm] = F.h.late_prob(m, X[te], e[te], 1.0, mb); r["n_" + nm] = int(s.sum())
        pd.DataFrame(r).to_parquet(f, index=False); print(name, tau.date(), L, f"{time.time()-t0:.0f}s", flush=True)
