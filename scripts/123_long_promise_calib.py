"""E24(docs/plan_E24_26.md) → results/followup/e24_calib.csv"""
import importlib.util, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score as A
s = importlib.util.spec_from_file_location("s100", "scripts/100_e15_summary.py"); S = importlib.util.module_from_spec(s); s.loader.exec_module(S)
rng = np.random.default_rng(S.SEED); D = S.load(); out = []
lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
def rec(y, p): i = np.argsort(-p, kind="stable")[:int(np.ceil(len(y) * .1))]; return y[i].sum() / y.sum()
for n in ("philly", "boston", "boston2023"):
    d = D[n].copy(); d["t"] = pd.to_datetime(d.tau); d["mat"] = d.t + pd.to_timedelta(7 + d.e, unit="D"); d["b"] = d.e >= 90; d["x"] = lg(d.W.to_numpy()); R = []
    for t, g in d.groupby("t"):
        past = d[(d.t < t) & (d.mat <= t)]; p = g.W.to_numpy().copy(); done = [0, 0]
        for b in (False, True):
            q, m = past[past.b == b], (g.b == b).to_numpy()
            if len(q) >= 200 and min(q.y.sum(), (1 - q.y).sum()) >= 10 and m.any():
                p[m] = LogisticRegression(C=1.).fit(q[["x"]], q.y).predict_proba(g.loc[m, ["x"]])[:, 1]; done[b] = 1
        y = g.y.to_numpy(); m = g.b.to_numpy()
        R.append(dict(data=n, tau=t, cal_in=done[0], cal_long=done[1], **{f"rec_{k}": rec(y, v) for k, v in (("W", g.W.to_numpy()), ("cal", p), ("K", g.K.to_numpy()), ("M", g.M.to_numpy()))},
                      auc_W=A(y, g.W), auc_cal=A(y, p), lW=g.W[m].mean() if m.any() else np.nan, lc=p[m].mean() if m.any() else np.nan, ly=y[m].mean() if m.any() else np.nan))
    r = pd.DataFrame(R); r = r[r.cal_long == 1] if r.cal_long.any() else r; o = dict(set=n, n_tau=len(r), **r[[c for c in r if c[:4] in ("rec_", "auc_") or c in ("lW", "lc", "ly")]].mean())
    for k, x in (("cal_W", r.rec_cal - r.rec_W), ("cal_K", r.rec_cal - r.rec_K), ("cal_M", r.rec_cal - r.rec_M), ("dauc", r.auc_cal - r.auc_W)): o[k], o[k + "_lo"], o[k + "_hi"], *_ = S.ci(r.assign(x=x), "x", S.BLOCK[n], rng)
    out.append(o)
r = pd.DataFrame(out); r.to_csv("results/followup/e24_calib.csv", index=False); print(r.round(4).T.to_string())
