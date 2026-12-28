"""E37-B(docs/plan_E37_loss_cost.md). 비용비 k = c/phi 별 임계 정책의 순이득 → results/tuned/e37_cost.csv, e37_cost_by_tau.csv"""
import glob, importlib.util, os
import numpy as np, pandas as pd
s = importlib.util.spec_from_file_location("s100", "scripts/100_e15_summary.py"); S = importlib.util.module_from_spec(s); s.loader.exec_module(S); S.BLOCK["philly"] = 7
SM, OUT = ("W", "M", "K", "cM", "cK"), "results/tuned/"; by, res = [], []; rng = np.random.default_rng(S.SEED); ch = pd.concat([pd.read_csv(f) for f in (OUT + "e33_choice.csv", OUT + "e33_choice_philly.csv") if os.path.exists(f)]).drop_duplicates(["set", "data", "tau"]); ch["tk"] = ch.tau.astype(str).str[:19]
for name in S.BLOCK:
    u, D = S.UNIT.get(name, "D"), []
    for f in sorted(glob.glob(f"outputs/e33/{name}__*.parquet")):
        g = pd.read_parquet(f); c = ch[(ch.set == name) & (ch.data == g.data.iat[0]) & (ch.tk == str(g.tau.iat[0])[:19])]; assert len(c) == 1, (f, len(c)); c = c.iloc[0]
        D.append(dict(data=g.data.iat[0], tau=pd.Timestamp(g.tau.iat[0]), y=g.y.to_numpy(float), mat=(pd.Timestamp(g.tau.iat[0]) + pd.to_timedelta(S.HOR[name] + g.e, unit=u)).to_numpy().astype("datetime64[ns]"), **{a: g[f"{a}_{int(c['c_' + a])}"].to_numpy(float) for a in SM}))
    pi = np.concatenate([q["y"] for q in D]).mean()
    for m in (.5, 1, 2, 4):
        od = m * pi / (1 - pi); k = od / (1 + od); R = []
        for q in D:
            P = [z for z in D if z["data"] == q["data"] and z["tau"] < q["tau"]]; o = dict(set=name, data=q["data"], tau=q["tau"], m=m, k=k, n=len(q["y"]), all=1000 * (q["y"] - k).mean(), none=0.); ok = False
            if P: mk = np.concatenate([z["mat"] for z in P]) <= np.datetime64(q["tau"]); yp = np.concatenate([z["y"] for z in P])[mk]; ok = len(yp) >= 200 and yp.sum() >= 10
            for a in SM:
                if ok:
                    pp = np.concatenate([z[a] for z in P])[mk]; i = np.argsort(-pp, kind="stable"); v = np.r_[0, np.cumsum(yp[i] - k)]; ps = pp[i]; end = np.r_[True, ps[:-1] != ps[1:], True]; v[~end] = -np.inf; j = int(np.argmax(v)); th = np.inf if j == 0 else (-np.inf if j == len(ps) else (ps[j - 1] + ps[j]) / 2)
                else: th = k
                tr = q[a] > th; o[a] = 1000 * ((q["y"] - k) * tr).mean(); o["t_" + a] = tr.mean()
            R.append(o)
        R = pd.DataFrame(R); by.append(R); r = dict(set=name, m=m, k=k, late=pi, n=len(R), **{a: R[a].mean() for a in SM + ("all",)}, **{"t_" + a: R["t_" + a].mean() for a in SM})
        for a, b in (("W", "K"), ("W", "M"), ("W", "cK"), ("W", "cM"), ("cM", "cK")): r[a + b], r[a + b + "_lo"], r[a + b + "_hi"], *_ = S.ci(R.assign(x=R[a] - R[b]), "x", S.BLOCK[name], rng)
        res.append(r)
pd.concat(by).to_csv(OUT + "e37_cost_by_tau.csv", index=False); r = pd.DataFrame(res); r.to_csv(OUT + "e37_cost.csv", index=False)
F = lambda k: [f"{a:+.1f} [{b:+.1f},{c:+.1f}]" for a, b, c in zip(r[k], r[k + "_lo"], r[k + "_hi"])]; pd.set_option("display.width", 260); print(r[["set", "m", "k", "W", "M", "K", "cM", "cK", "all", "t_W"]].round(2).assign(WK=F("WK"), WcK=F("WcK"), WcM=F("WcM"), cMcK=F("cMcK")).to_string())
