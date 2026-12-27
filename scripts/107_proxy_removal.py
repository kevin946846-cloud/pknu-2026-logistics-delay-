"""E19(docs/plan_E19_proxy_removal.md). 사용: OMP_NUM_THREADS=1 python scripts/107_proxy_removal.py {lade|meituan}; 출력: results/followup/e19_<data>.csv"""
import glob, importlib.util, os, sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score as A
s = importlib.util.spec_from_file_location("s98", Path(__file__).parent / "98_full_decomp.py"); F = importlib.util.module_from_spec(s); s.loader.exec_module(F)
DROP = sys.argv[2].split(",") if len(sys.argv) > 2 else ["hour", "dow", "load2h"]; TAG = "_" + "_".join(DROP) if len(sys.argv) > 2 else ""
out = []
def rec10(y, p):  # 상위 10% 포착률(scripts/100 과 같은 규칙)
    ix = np.argsort(-p, kind="stable")[:max(1, int(np.ceil(len(y) * .1)))]; return y[ix].sum() / y.sum()
def rec(key, y, p):
    out.append({**key, "late": y.mean(), **{"auc_" + k: A(y, v) for k, v in p.items()}, **{"rec_" + k: rec10(y, v) for k, v in p.items()}, **{"mean_" + k: v.mean() for k, v in p.items()}})
    pd.DataFrame(out).to_csv(f"results/followup/e19_{sys.argv[1]}{TAG}.csv", index=False); print(out[-1], flush=True)
if sys.argv[1] == "lade":
    L = F._load("l46", "46_lade_deadline_hazard.py"); L.lgbm = lambda seed=0: F.h.lgbm(seed); lade = L.lade
    pick = [Path(f).stem.split("__")[1].split("_") for f in sorted(glob.glob("outputs/e15/lade__*.parquet"))[::5]]
    for f0 in sorted(glob.glob("data/external/lade/pickup_*.parquet")):
        d = lade.load_city(f0); city = d.city.iat[0]; X = lade.features(d); lead = X["lead"].to_numpy(); Z = X.drop(columns=DROP)
        T, e = d["T"].to_numpy(), d.e.to_numpy(); y = (T > e).astype(int)
        for c, day in pick:
            if c != city: continue
            tau = pd.Timestamp(day) + pd.Timedelta(hours=12); te = ((d.a >= tau) & (d.a < tau + pd.Timedelta(hours=lade.TEST_H))).to_numpy()
            C = (tau - d.a).dt.total_seconds().to_numpy() / 3600; win = ((d.a >= tau - pd.Timedelta(hours=24)) & (d.a < tau)).to_numpy()
            cl = win & (d.p <= tau).to_numpy(); dur = np.where(cl, T, C); p = {}
            for nm, s in (("W", win), ("K", win & (cl | (e <= C))), ("M", win & (e <= C))):
                m = L.fit_dth(Z[s], dur[s], cl[s], e[s], lead[s], rel=True); p[nm] = np.exp(L.log_surv(m, Z[te], e[te], e[te], lead[te], rel=True))
            rec({"data": city, "tau": str(tau)}, y[te], p)
else:
    for i, (tau, go) in enumerate(F.meituan()):
        if i % 2 and not os.environ.get("ALL84"): continue
        X, dur, cl, e, win, C, te, y, BIN, MAXB = go(); Z = X.drop(columns=["load30", "weekend"]); p = {}
        for nm, s in (("W", win), ("K", win & (cl | (e <= C))), ("M", win & (e <= C))):
            m, _ = F.h.fit_dth(Z[s].reset_index(drop=True), dur[s], cl[s], e[s], BIN, MAXB); p[nm] = F.h.late_prob(m, Z[te], e[te], BIN, MAXB)
        rec({"data": "meituan", "tau": tau}, y[te], p)
