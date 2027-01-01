"""E50(docs/plan_E50_split_window.md) 표본과 보정의 몫, 결합 규칙, 용량별 포착률 → results/tuned/e50_summary.csv, e50_diff.csv, e50_by_tau.csv, e50_rel.csv
기호: cK, cM 보정 없음, o 절편 보정, H 결합 규칙(짧은 약속은 cMo, 창 이상의 약속은 cKo), W 전체 창 위험 모형. 사용: python scripts/186_split_hybrid_capacity.py"""

import glob
import numpy as np, pandas as pd
from scipy.optimize import brentq
from scipy.stats import t as Tq
from sklearn.metrics import roc_auc_score as A

R = "results/tuned/"
B = 4000
rng = np.random.default_rng(20270101)
SETS = ["boston", "boston2023", "philly", "dc", "meituan", "olist2018", "olist2017", "lade"]
CITY = SETS[:4]
BLOCK = dict(boston=3, boston2023=3, meituan=3, olist2018=5, olist2017=3, philly=7, lade=2, dc=7)
HOR = dict(boston=7, boston2023=7, philly=7, dc=7, olist2018=7, olist2017=7)
UNIT = dict(meituan="m", lade="h")
ALL = ["cK", "cKo", "cM", "cMo", "H", "W"]
Q = (5, 10, 20, 30)
sg = lambda z: 1 / (1 + np.exp(-z))
lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
import importlib.util

s_ = importlib.util.spec_from_file_location("s100", "scripts/100_e15_summary.py")
S0 = importlib.util.module_from_spec(s_)
s_.loader.exec_module(S0)
HOR.update({k: S0.HOR[k] for k in ("meituan", "lade")})


def rec(y, p, q):
    return y[np.argsort(-p, kind="stable")[: max(1, int(np.ceil(len(y) * q)))]].sum() / y.sum()


def off(z, y):
    return brentq(lambda c: sg(z + c).sum() - y.sum(), -40, 40)


def thr(y, p, k):
    if len(y) < 200 or y.sum() < 10:
        return k
    o = np.argsort(-p, kind="stable")
    v = np.r_[0, np.cumsum(y[o] - k)]
    ps = p[o]
    v[~np.r_[True, ps[:-1] != ps[1:], True]] = -np.inf
    q = int(np.argmax(v))
    return np.inf if q == 0 else -np.inf if q == len(ps) else (ps[q - 1] + ps[q]) / 2


def strata(st):
    return [np.flatnonzero(st == c) for c in dict.fromkeys(st)]


def boot(x, st, b):
    x = np.asarray(x, float)
    parts = []
    for ix in strata(st):
        n = len(ix)
        parts.append(
            x[ix][
                (rng.integers(0, max(n - b, 0) + 1, (B, int(np.ceil(n / b))))[..., None] + np.arange(b)).reshape(B, -1)[:, :n] % n
            ]
        )
    return [x.mean(), *np.quantile(np.concatenate(parts, 1).mean(1), [0.025, 0.975, 0.05, 0.95])]


def load(name):
    if name == "dc":
        ch = pd.read_csv(R + "e40_choice.csv")
        ch = ch[ch.rule == "logloss"].set_index("tau")
        return [
            (pd.Timestamp(str(g.tau.iat[0])), "dc", g, ch.loc[str(g.tau.iat[0])[:10]].to_dict())
            for g in map(pd.read_parquet, sorted(glob.glob("outputs/e40/*.parquet")))
        ]
    ch = pd.concat([pd.read_csv(R + f) for f in ("e33_choice.csv", "e33_choice_philly.csv")]).drop_duplicates(
        ["set", "data", "tau"]
    )
    ch = ch[ch.set == name]
    ch.index = ch.data.astype(str) + "|" + ch.tau.astype(str).str[:19]
    return sorted(
        [
            (
                pd.Timestamp(g.tau.iat[0]),
                str(g.data.iat[0]),
                g,
                {a: ch.loc[f"{g.data.iat[0]}|{str(g.tau.iat[0])[:19]}", "c_" + a] for a in ("W", "cK", "cM")},
            )
            for g in map(pd.read_parquet, glob.glob(f"outputs/e33/{name}__*.parquet"))
        ],
        key=lambda q: (q[1], q[0]),
    )


SM, DF, BT, REL = [], [], [], []
for name in SETS:
    D = load(name)
    L = dict(lade=24.0, meituan=120.0).get(name, 90.0)
    u = UNIT.get(name, "D")
    u = {"m": "min", "h": "h", "D": "D"}[u]
    pi = np.concatenate([g.y for _, _, g, _ in D]).mean()
    kap = {m: m * pi / (1 - pi) / (1 + m * pi / (1 - pi)) for m in (0.5, 4.0)}
    rows = []
    for city in dict.fromkeys(d[1] for d in D):
        C = [d for d in D if d[1] == city]
        Y = np.concatenate([d[2].y.to_numpy(float) for d in C])
        E = np.concatenate([d[2].e.to_numpy(float) for d in C])
        mat = np.concatenate(
            [
                (
                    (d[0] + pd.to_timedelta(HOR[name] + d[2].e.to_numpy(float), unit=u))
                    .tz_localize(None)
                    .to_numpy()
                    .astype("datetime64[ns]")
                    if d[0].tzinfo
                    else (d[0] + pd.to_timedelta(HOR[name] + d[2].e.to_numpy(float), unit=u)).to_numpy().astype("datetime64[ns]")
                )
                for d in C
            ]
        )
        src = np.concatenate([np.full(len(d[2]), i) for i, d in enumerate(C)])
        PP = {
            a: {i: np.concatenate([d[2][f"{a}_{i}"].to_numpy(float) for d in C]) for i in sorted({int(d[3][a]) for d in C})}
            for a in ("cK", "cM", "W")
        }
        for j, (tau, _, g, c) in enumerate(C):
            m = (mat <= np.datetime64(tau.tz_localize(None) if tau.tzinfo else tau)) & (src < j)
            now = src == j
            y, e, yy, ee = Y[now], E[now], Y[m], E[m]
            if not 5 <= y.sum() <= len(y) - 5:
                continue
            ed = np.array([L]) if name in CITY else (np.quantile(ee, [1 / 3, 2 / 3]) if len(ee) else np.array([L]))
            gb, gp = np.searchsorted(ed, e, "right"), np.searchsorted(ed, ee, "right")
            cur, past = {}, {}
            nc = 0
            for a in ("cK", "cM", "W"):
                cur[a], past[a] = PP[a][int(c[a])][now], PP[a][int(c[a])][m]
            for a in ("cK", "cM"):
                v, pv = cur[a].copy(), past[a].copy()
                for b in range(len(ed) + 1):
                    s = gp == b
                    if s.sum() >= 200 and min(yy[s].sum(), (1 - yy[s]).sum()) >= 10:
                        z = lg(past[a][s])
                        k = off(z, yy[s])
                        pv[s] = sg(z + k)
                        v[gb == b] = sg(lg(cur[a][gb == b]) + k)
                        nc += 1
                cur[a + "o"], past[a + "o"] = v, pv
            lo, lp = e >= L, ee >= L
            cur["H"], past["H"] = np.where(lo, cur["cKo"], cur["cMo"]), np.where(lp, past["cKo"], past["cMo"])
            qr = yy.mean() if len(yy) >= 200 and yy.sum() >= 10 else 0.1
            r = dict(set=name, data=city, tau=str(tau), n=len(y), late=y.sum(), cal=nc, beyond=lo.mean(), qrate=qr)
            for a in ALL:
                v = cur[a]
                r["auc_" + a] = A(y, v)
                r["sum_" + a] = v.sum()
                r["aucL_" + a] = A(y[lo], v[lo]) if 5 <= y[lo].sum() <= lo.sum() - 5 else np.nan
                r["qr_" + a] = rec(y, v, qr)
                for q in Q:
                    r[f"q{q}_{a}"] = rec(y, v, q / 100)
                for mm, kk in kap.items():
                    r[f"nb{mm:g}_{a}"] = 1000 * ((y - kk) * (v > thr(yy, past[a], kk))).mean()
            rows.append(r)
            if name in CITY:
                for b in range(5):
                    w = np.searchsorted([30, 60, 90, 180], e, "right") == b
                    REL.append(dict(set=name, bin=b, n=w.sum(), y=y[w].sum(), **{a: cur[a][w].sum() for a in ALL}))
    t = pd.DataFrame(rows)
    BT.append(t)
    st = t.data.to_numpy()
    print(name, len(t), flush=True)
    for a in ALL:
        SM.append(
            dict(
                set=name,
                method=a,
                n=len(t),
                auc=t["auc_" + a].mean(),
                aucL=t["aucL_" + a].mean(),
                level=t["sum_" + a].sum() / t.late.sum(),
                **{f"q{q}": t[f"q{q}_{a}"].mean() for q in Q},
                qr=t["qr_" + a].mean(),
                cheap=t["nb0.5_" + a].mean(),
                costly=t["nb4_" + a].mean(),
            )
        )

    def add(lab, f):
        o = dict(set=name, pair=lab, n=len(t))
        o.update(zip(("est", "lo", "hi", "lo90", "hi90"), boot(f("auc_"), st, BLOCK[name])))
        x = np.asarray(f("auc_"), float)
        g = pd.Series(x).groupby([st, pd.Series(st).groupby(st).cumcount().to_numpy() // BLOCK[name]]).mean().to_numpy()
        h = Tq.ppf(0.975, len(g) - 1) * g.std(ddof=1) / len(g) ** 0.5
        o["t_lo"], o["t_hi"] = g.mean() - h, g.mean() + h
        for k, p in [(f"q{q}", f"q{q}_") for q in Q] + [("qr", "qr_"), ("nb0.5", "nb0.5_"), ("nb4", "nb4_")]:
            o[k], o[k + "_lo"], o[k + "_hi"], *_ = boot(f(p), st, BLOCK[name])
        z = f("aucL_").dropna()
        if len(z) >= 8:
            o["L"], o["L_lo"], o["L_hi"], *_ = boot(z, st[z.index], BLOCK[name])
            o["L_n"] = len(z)
        DF.append(o)

    for a, b in (
        ("cKo", "cK"),
        ("cMo", "cKo"),
        ("cM", "cK"),
        ("cMo", "cK"),
        ("cMo", "cM"),
        ("H", "cMo"),
        ("H", "cKo"),
        ("H", "cK"),
        ("W", "H"),
        ("W", "cMo"),
        ("W", "cKo"),
        ("W", "cM"),
        ("W", "cK"),
    ):
        add(f"{a} - {b}", lambda p, a=a, b=b: t[p + a] - t[p + b])
    add("interaction", lambda p: t[p + "cMo"] - t[p + "cM"] - t[p + "cKo"] + t[p + "cK"])
pd.concat(BT).to_csv(R + "e50_by_tau.csv", index=False)
s = pd.DataFrame(SM)
s.to_csv(R + "e50_summary.csv", index=False)
d = pd.DataFrame(DF)
d.to_csv(R + "e50_diff.csv", index=False)
r = pd.DataFrame(REL).groupby(["set", "bin"], sort=False).sum().reset_index()
r.to_csv(R + "e50_rel.csv", index=False)
