"""E53(docs/plan_E50_split_window.md) 절편 보정이 되찾는 AUC를 지연-정시 쌍의 종류로 나눈다(민원 자료 넷).
사용: PYTHONPATH=. python scripts/190_recal_decomp.py → results/tuned/e53_by_tau.csv, e53_summary.csv

B는 약속이 창 이상인 건, R은 나머지이다. 쌍의 종류는 (지연 건의 집단, 정시 건의 집단)으로 적는다.
AUC = BB + BR + RB + RR 이고, 각 항은 (그 종류의 쌍에서 이긴 수, 동점은 1/2) / (전체 쌍의 수)이다.
절편 보정은 집단 안의 순서를 바꾸지 않으므로 BB와 RR은 그대로여야 한다."""
from pathlib import Path

import numpy as np
import pandas as pd

src = Path("scripts/186_split_hybrid_capacity.py").read_text()
ns = {"__name__": "x"}
exec(compile(src[:src.index("SM, DF, BT, REL = ")], "186", "exec"), ns)
load, boot, off, sg, lg, BLOCK, HOR, R = (ns[k] for k in ("load", "boot", "off", "sg", "lg", "BLOCK", "HOR", "R"))
WINDOW = 90.0
TERMS = ("BB", "BR", "RB", "RR")
GRID = np.arange(-8, 8.01, 0.05)


def wins(late, ontime):
    """지연 건의 점수가 정시 건보다 높은 쌍의 수(동점은 1/2)."""
    s = np.sort(ontime)
    return (np.searchsorted(s, late, "left") + np.searchsorted(s, late, "right")).sum() / 2


def split(y, p, long_):
    pairs = y.sum() * (1 - y).sum()
    group = {"B": long_, "R": ~long_}
    return {t: wins(p[(y == 1) & group[t[0]]], p[(y == 0) & group[t[1]]]) / pairs for t in TERMS}


def calibrate(score, e, past_score, past_y, past_e):
    """집단마다 평균 예측이 과거 지연률과 같아지게 절편만 옮긴다."""
    z = lg(score).copy()
    for now, past in ((e < WINDOW, past_e < WINDOW), (e >= WINDOW, past_e >= WINDOW)):
        if past.sum() >= 200 and min(past_y[past].sum(), (1 - past_y[past]).sum()) >= 10:
            z[now] += off(lg(past_score[past]), past_y[past])
    return z


def naive(t):
    return t.tz_localize(None) if t.tzinfo else t


rows = []
for name in ("boston", "boston2023", "philly", "dc"):
    D = load(name)
    for j, (tau, _, g, c) in enumerate(D):
        y, e = g.y.to_numpy(float), g.e.to_numpy(float)
        if not 5 <= y.sum() <= len(y) - 5:
            continue
        past = []
        for t0, _, g0, _ in D[:j]:
            due = naive(t0) + pd.to_timedelta(HOR[name] + g0.e.to_numpy(float), unit="D")
            past.append(g0[np.asarray(due <= naive(tau))])
        past = pd.concat(past) if past else g.iloc[:0]
        py, pe = past.y.to_numpy(float), past.e.to_numpy(float)
        kK, kM = f"cK_{int(c['cK'])}", f"cM_{int(c['cM'])}"
        z = {"cK": lg(g[kK].to_numpy(float)), "cM": lg(g[kM].to_numpy(float))}
        z["cKo"] = calibrate(g[kK].to_numpy(float), e, past[kK].to_numpy(float), py, pe)
        z["cMo"] = calibrate(g[kM].to_numpy(float), e, past[kM].to_numpy(float), py, pe)
        B = e >= WINDOW
        z["H"] = np.where(B, z["cKo"], z["cMo"])
        pB, nB = y[B].sum() / y.sum(), (1 - y[B]).sum() / (1 - y).sum()
        r = {"set": name, "tau": str(tau), "pB": pB, "nB": nB, "cap": pB * nB}
        for a, v in z.items():
            s = split(y, v, B)
            r.update({f"{t}_{a}": s[t] for t in TERMS})
            r["auc_" + a] = sum(s.values())
        # 사후에만 알 수 있는, 그 시점의 AUC를 가장 크게 하는 절편(보정한 점수에서 긴 약속만 더 옮긴다)
        if B.any():
            base = z["cKo"]
            r["best"] = max(sum(split(y, base + d * B, B).values()) for d in GRID)
        else:
            r["best"] = r["auc_cKo"]
        rows.append(r)
    print(name, len(rows), flush=True)
t = pd.DataFrame(rows)
assert (t.BB_cKo - t.BB_cK).abs().max() < 2e-3 and (t.RR_cKo - t.RR_cK).abs().max() < 2e-3
ref = pd.read_csv(R + "e50_by_tau.csv")
for name, g in t.groupby("set"):
    q = ref[ref.set == name]
    for a in ("cK", "cKo", "cMo", "H"):
        assert abs(g["auc_" + a].mean() - q["auc_" + a].mean()) < 5e-4, (name, a)
out = []
for name, g in t.groupby("set", sort=False):
    st = np.array([name] * len(g))
    items = {"gain": g.auc_cKo - g.auc_cK, **{f"gain_{k}": g[k + "_cKo"] - g[k + "_cK"] for k in TERMS}, "hybrid": g.auc_H - g.auc_cMo, **{f"hybrid_{k}": g[k + "_H"] - g[k + "_cMo"] for k in TERMS}, "cap": g.cap, "pB": g.pB, "nB": g.nB, "short_of_best": g.best - g.auc_cKo}
    for k, x in items.items():
        est, lo, hi, *_ = boot(x, st, BLOCK[name])
        out.append(dict(set=name, item=k, n=len(g), est=est, lo=lo, hi=hi))
t.to_csv(R + "e53_by_tau.csv", index=False)
s = pd.DataFrame(out)
s.to_csv(R + "e53_summary.csv", index=False)
print(s.assign(v=s.est.round(4).astype(str) + " [" + s.lo.round(4).astype(str) + ", " + s.hi.round(4).astype(str) + "]").pivot(index="item", columns="set", values="v").to_string())
