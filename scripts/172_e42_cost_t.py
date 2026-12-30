"""대입 분류기의 비용(161번과 같은 임계 규칙)과 시점이 적은 자료의 t 구간 → results/tuned/e42_cost.csv, e42_t.csv"""
import glob, importlib.util
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import t as T
s = importlib.util.spec_from_file_location("s100", "scripts/100_e15_summary.py"); S = importlib.util.module_from_spec(s); s.loader.exec_module(S); BL = {**S.BLOCK, "philly": 7, "dc": 7}; HOR = {**S.HOR, "dc": 7}; R0 = "results/tuned/"
ch = pd.read_csv(R0 + "e42_choice.csv"); ch["tk"] = ch.tau.astype(str).str[:19]; SM = ("W", "cK", "cM", "cImp"); rng = np.random.default_rng(S.SEED); res, by, tt = [], [], []
def tint(x, g, b):  # 블록 평균의 t 구간(164번과 같은 방식)
    x = np.asarray(x, float); m = pd.Series(x).groupby(np.arange(len(x)) // b).agg(["mean", "size"]); m = m[m["size"] >= m["size"].max() / 2]["mean"]; h = T.ppf(.975, len(m) - 1) * m.std() / len(m)**.5; return m.mean() - h, m.mean() + h, len(m)
if not glob.glob("outputs/e42/*.parquet"): raise SystemExit("outputs/e42 가 없습니다. 저장된 결과는 그대로 둡니다.")
for name in BL:
    D = []
    for f in sorted(glob.glob(f"outputs/e42/{name}__*.parquet")):
        g = pd.read_parquet(f); r = pd.read_parquet(Path("outputs/e40") / (str(g.tau.iat[0]) + ".parquet") if name == "dc" else Path("outputs/e33") / Path(f).name); c = ch[(ch.set == name) & (ch.data == g.data.iat[0]) & (ch.tk == str(g.tau.iat[0])[:19])].iloc[0]; tau = pd.Timestamp(str(g.tau.iat[0]))
        D.append(dict(data=g.data.iat[0], tau=tau, y=g.y.to_numpy(float), mat=(tau + pd.to_timedelta(HOR[name] + g.e, unit=S.UNIT.get(name, "D"))).to_numpy().astype("datetime64[ns]"), **{a: (g if a == "cImp" else r)[f"{a}_{int(c[a])}"].to_numpy(float) for a in SM}))
    pi = np.concatenate([q["y"] for q in D]).mean()
    for m in (.5, 1, 2, 4):
        od = m * pi / (1 - pi); k = od / (1 + od); R = []
        for q in D:
            P = [z for z in D if z["data"] == q["data"] and z["tau"] < q["tau"]]; o = dict(set=name, data=q["data"], tau=q["tau"], m=m); ok = False
            if P: mk = np.concatenate([z["mat"] for z in P]) <= np.datetime64(q["tau"]); yp = np.concatenate([z["y"] for z in P])[mk]; ok = len(yp) >= 200 and yp.sum() >= 10
            for a in SM:
                th = k
                if ok: pp = np.concatenate([z[a] for z in P])[mk]; i = np.argsort(-pp, kind="stable"); v = np.r_[0, np.cumsum(yp[i] - k)]; ps = pp[i]; v[~np.r_[True, ps[:-1] != ps[1:], True]] = -np.inf; j = int(np.argmax(v)); th = np.inf if j == 0 else (-np.inf if j == len(ps) else (ps[j - 1] + ps[j]) / 2)
                o[a] = 1000 * ((q["y"] - k) * (q[a] > th)).mean()
            R.append(o)
        R = pd.DataFrame(R); by.append(R); r = dict(set=name, m=m, k=k, **{a: R[a].mean() for a in SM})
        for a, b in (("cImp", "cK"), ("cImp", "cM"), ("W", "cImp"), ("cM", "cK"), ("W", "cM")):
            q_ = f"{a}-{b}"; x = R[a] - R[b]; r[q_], r[q_ + "_lo"], r[q_ + "_hi"], *_ = S.ci(R.assign(x=x), "x", BL[name], rng)
            if len(R) < 40: l, h, n = tint(x, None, BL[name]); tt.append(dict(set=name, what=f"cost {m}", contrast=q_, est=x.mean(), lo=l, hi=h, blocks=n))
        res.append(r)
r = pd.DataFrame(res); r.to_csv(R0 + "e42_cost.csv", index=False)
b = pd.read_csv(R0 + "e42_by_tau.csv")
for n in ("boston2023", "olist2018", "olist2017"):
    g = b[b.set == n].sort_values("tau")
    for p, w in (("auc_", "AUC"), ("rec_", "capture")):
        for a, c in (("cM", "cK"), ("cImp", "cK"), ("cImp", "cM"), ("W", "cImp"), ("W", "cK"), ("W", "cM"), ("W", "K"), ("W", "M")):
            x = g[p + a] - g[p + c]; l, h, k = tint(x, None, BL[n]); tt.append(dict(set=n, what=w, contrast=f"{a}-{c}", est=x.mean(), lo=l, hi=h, blocks=k))
t = pd.DataFrame(tt); t.to_csv(R0 + "e42_t.csv", index=False); pd.set_option("display.width", 220)
print(pd.DataFrame({q: [f"{x:+.1f} [{l:+.1f},{h:+.1f}]" for x, l, h in zip(r[q], r[q + "_lo"], r[q + "_hi"])] for q in ("cImp-cK", "cImp-cM", "W-cImp", "cM-cK")}, index=[r.set, r.m]).to_string()); print(t[t.what.isin(["AUC", "capture"])].round(4).to_string()); print(t[t.what.str.startswith("cost") & t.contrast.isin(["cM-cK", "cImp-cK", "W-cM"])].round(1).to_string())
