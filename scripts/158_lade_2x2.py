"""E36-4. fixed/ 에서 TUNE_CFG=5 로 실행: python scripts/158_lade_2x2.py {12|24} {all|part}"""
import glob, importlib.util, sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score as A
s = importlib.util.spec_from_file_location("s98", Path(__file__).parent / "98_full_decomp.py"); F = importlib.util.module_from_spec(s); s.loader.exec_module(F)
cap, how, out = float(sys.argv[1]), sys.argv[2], []
class Unw:  # 중도절단된 구간을 끝까지 관찰한 것으로 센다
    def __init__(self, seed=0): self.m = F.h.lgbm(seed)
    def fit(self, P, y, sample_weight=None): self.m.fit(P, y); return self
    def __getattr__(self, k): return getattr(self.__dict__["m"], k)
L = F._load("l46", "46_lade_deadline_hazard.py"); lade = L.lade; L.MAXB = int(round(cap / L.BIN)); L.lgbm = Unw if how == "all" else (lambda seed=0: F.h.lgbm(seed))
done = pd.read_csv("results/followup/e20_lade.csv").tau.tolist()
for f0 in sorted(glob.glob("data/external/lade/pickup_*.parquet")):
    d = lade.load_city(f0); city = d.city.iat[0]; X = lade.features(d); lead = X["lead"].to_numpy(); T, e = d["T"].to_numpy(), d.e.to_numpy(); y = (T > e).astype(int)
    for ts in [t.split("|")[1] for t in done if t.split("|")[0] == city]:
        tau = pd.Timestamp(ts); te = ((d.a >= tau) & (d.a < tau + pd.Timedelta(hours=lade.TEST_H))).to_numpy(); C = (tau - d.a).dt.total_seconds().to_numpy() / 3600
        win = ((d.a >= tau - pd.Timedelta(hours=24)) & (d.a < tau)).to_numpy(); cl = win & (d.p <= tau).to_numpy(); dur = np.where(cl, T, C); r = dict(data=city, tau=ts, cap=cap, how=how, n=int(te.sum()), late=y[te].mean())
        for nm, m in (("W", win), ("M", win & (e <= C))):
            q = L.fit_dth(X[m], dur[m], cl[m], e[m], lead[m], rel=True); p = np.exp(L.log_surv(q, X[te], e[te], e[te], lead[te], rel=True)); r["auc_" + nm] = A(y[te], p); r["mean_" + nm] = p.mean()
        out.append(r); pd.DataFrame(out).to_csv(f"results/followup/e36_lade_{int(cap)}_{how}.csv", index=False); print(r, flush=True)
