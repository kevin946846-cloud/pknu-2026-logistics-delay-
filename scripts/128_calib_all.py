"""E27-3: 같은 보정을 세 표본에 적용 → results/followup/e27_calib_all.csv"""
import importlib.util, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score as A
s = importlib.util.spec_from_file_location("s100", "scripts/100_e15_summary.py"); S = importlib.util.module_from_spec(s); s.loader.exec_module(S)
rng = np.random.default_rng(S.SEED); D = S.load(); out = []
lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
def rec(y, p): i = np.argsort(-p, kind="stable")[:int(np.ceil(len(y) * .1))]; return y[i].sum() / y.sum()
for n in ("philly", "boston", "boston2023"):
    d = D[n].copy(); d["t"] = pd.to_datetime(d.tau); d["mat"] = d.t + pd.to_timedelta(7 + d.e, unit="D"); d["b"] = d.e >= 90; R = []
    for t, g in d.groupby("t"):
        past = d[(d.t < t) & (d.mat <= t)]; y = g.y.to_numpy(); r = dict(data=n, tau=t, cal_long=0)
        for m_ in "WKM":
            p = g[m_].to_numpy().copy(); r["rec0_" + m_] = rec(y, p); r["auc0_" + m_] = A(y, p)
            for b in (False, True):
                q, m = past[past.b == b], (g.b == b).to_numpy()
                if len(q) >= 200 and min(q.y.sum(), (1 - q.y).sum()) >= 10 and m.any():
                    p[m] = LogisticRegression(C=1.).fit(lg(q[[m_]].to_numpy()), q.y).predict_proba(lg(g.loc[m, [m_]].to_numpy()))[:, 1]; r["cal_long"] |= int(b)
            r["rec_" + m_] = rec(y, p); r["auc_" + m_] = A(y, p)
        R.append(r)
    r = pd.DataFrame(R); r = r[r.cal_long == 1]; o = dict(set=n, n_tau=len(r), **r[[c for c in r if c[:3] in ("rec", "auc")]].mean())
    for k, x in (("rWK", r.rec_W - r.rec_K), ("rWM", r.rec_W - r.rec_M), ("aWK", r.auc_W - r.auc_K), ("aWM", r.auc_W - r.auc_M)): o[k], o[k + "_lo"], o[k + "_hi"], *_ = S.ci(r.assign(x=x), "x", S.BLOCK[n], rng)
    out.append(o)
r = pd.DataFrame(out); r.to_csv("results/followup/e27_calib_all.csv", index=False); print(r.round(4).T.to_string())
