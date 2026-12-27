"""E31(docs/plan_E31_weight_diag.md). 사용: OMP_NUM_THREADS=1 python scripts/140_weight_diag.py <data>
출력: results/followup/e31_rates_<data>.csv, 311 자료는 e31_eval_<data>.csv"""
import glob, importlib.util, re, sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score as A
s = importlib.util.spec_from_file_location("s98", Path(__file__).parent / "98_full_decomp.py"); F = importlib.util.module_from_spec(s); s.loader.exec_module(F)
name = sys.argv[1]; rows, ev = [], []


def rates(tau, C, win, cl, dur, e, y, K, M):
    age = np.sort(C[win]); G = lambda t: 1 - np.searchsorted(age, t, side="left") / len(age)
    ok = win & np.isfinite(y) & (G(e) >= .02); K, M = K & ok, M & ok
    wK = 1 / G(np.minimum(np.where(cl, dur, np.inf), e))[K]; wM = 1 / G(e)[M]
    # 창 안 접수량이 고르면 G는 직선이다: 최대 편차로 불균일을 잰다
    rows.append(dict(data=name, tau=tau, n=int(ok.sum()), nK=int(K.sum()), nM=int(M.sum()), a_K=y[K].mean(), b_Kw=np.average(y[K], weights=wK), c_M=y[M].mean(), d_Mw=np.average(y[M], weights=wM), e_all=y[ok].mean(), ess=wK.sum() ** 2 / (wK ** 2).sum()))


if name == "lade":
    L = F._load("l46", "46_lade_deadline_hazard.py"); lade = L.lade; done = pd.read_csv("results/followup/e20_lade.csv").tau.tolist()
    for f0 in sorted(glob.glob("data/external/lade/pickup_*.parquet")):
        d = lade.load_city(f0); city = d.city.iat[0]; T, e = d["T"].to_numpy(), d.e.to_numpy(); y = (T > e).astype(float)
        for ts in [t.split("|")[1] for t in done if t.split("|")[0] == city]:
            tau = pd.Timestamp(ts); C = (tau - d.a).dt.total_seconds().to_numpy() / 3600; win = ((d.a >= tau - pd.Timedelta(hours=24)) & (d.a < tau)).to_numpy(); cl = win & (d.p <= tau).to_numpy()
            rates(city + "|" + ts, C, win, cl, np.where(cl, T, C), e, y, win & (cl | (e <= C)), win & (e <= C))
else:
    if name == "olist2018":
        sys.path.insert(0, "."); from src import config; from src.external import build_competition_format, load_tables
        AP = build_competition_format(load_tables(), start="2018-01-01", end="2018-09-03").sort_values("order_purchase_timestamp").reset_index(drop=True)[config.DECISION_COL["A"]]
    is311 = name in ("boston", "boston2023", "philly")
    if is311: WP = pd.read_parquet(f"outputs/{dict(boston='pred_all_boston', boston2023='pred_boston2023', philly='pred_philly')[name]}.parquet", columns=["tau", "y", "dth_dl"]); WP["tau"] = WP.tau.astype(str)
    want = set(pd.read_csv(f"results/followup/e20_{name}.csv").tau.astype(str)); gen = F.city311(name) if is311 else getattr(F, name)()
    for tau, go in gen:
        f = Path(f"outputs/e15/{name}__{re.sub('[^0-9A-Za-z-]', '_', str(tau))}.parquet")
        if str(tau) not in want and not (is311 and f.exists()): continue
        X, dur, cl, e, win, C, te, y, BIN, MAXB, *km = go()
        if str(tau) in want:
            if km: C = (pd.Timestamp(tau) - AP).dt.total_seconds().to_numpy() / 86400; K, M = km
            else: K, M = win & (cl | (e <= C)), win & (e <= C)
            rates(str(tau), C, win, cl, dur, e, y, K, M)
        if is311:
            q = dict(zip(go.__code__.co_freevars, [c.cell_contents for c in go.__closure__])); p = pd.read_parquet(f); assert len(p) == te.sum() and np.allclose(p.e, e[te]); v = WP[WP.tau == str(tau)]; assert (v.y.to_numpy() == p.y.to_numpy()).all(); p["W"] = v.dth_dl.to_numpy()
            bad = e[te] >= q["Cend"][te]; g = p[~bad]; r = dict(data=name, tau=str(tau), n=len(p), drop=int(bad.sum()), late0=p.y.mean(), late1=g.y.mean() if len(g) else np.nan)
            if len(g) and min(g.y.sum(), (1 - g.y).sum()) >= 5:
                for k in "WKMD": r["auc0_" + k] = A(p.y, p[k]); r["auc1_" + k] = A(g.y, g[k]); r["lvl1_" + k] = g[k].mean() / g.y.mean(); r["brier1_" + k] = ((g.y - g[k]) ** 2).mean()
            ev.append(r)
pd.DataFrame(rows).to_csv(f"results/followup/e31_rates_{name}.csv", index=False)
if ev: pd.DataFrame(ev).to_csv(f"results/followup/e31_eval_{name}.csv", index=False)
print(name, len(rows), len(ev), sum(r["drop"] for r in ev))
