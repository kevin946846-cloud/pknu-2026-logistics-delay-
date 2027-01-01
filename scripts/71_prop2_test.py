"""E6: 명제 2 를 교차 그룹 AUC 로 검정 (docs/plan_E3_E8.md).

모집단 계산(pop): 공통 약속 기간, 영향 비중 30%·50%, 배율 2·3, 충격(드리프트 시작 T0, 14일 경사) 뒤 1·2·4주에 판단.
  censored 점수 = ℓ + d̄_g − log e (그룹 g 의 학습 창 평균 log 드리프트; 중도절단 학습이 창 평균을 맞춘다는 근사)
  완료 건 점수 = ĥ_g(ℓ) − log e,  ĥ_g(ℓ) = E[log T | ℓ, g, T ≤ C] (창 안 코호트마다의 드리프트 d_c 를 그대로 반영)
  교차 AUC = 영향 그룹과 비영향 그룹 사이의 쌍만 센 AUC(라벨 대신 P(Y=1|x) 가중).
  지표 = [교차 AUC(censored) − 교차 AUC(완료 건)]_드리프트 − [같은 값]_무드리프트.
실험(exp): 모집단 지표가 0.002 이상인 칸이 있을 때만. 같은 칸 × 시드 20 의 반합성, 같은 지표, 시드 군집 부트스트랩, Holm.

사용: python scripts/71_prop2_test.py pop   →  outputs/e6_prop2_pop.csv
      python scripts/71_prop2_test.py exp   →  outputs/e6_prop2_exp.csv
"""
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, str(HERE / file))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


u = _load("u55", "55_semisynthetic_unified.py")
rq1, p34 = u.rq1, u.p34
SIG, W = rq1.SIGMA, float(rq1.W_DAYS)
SHARES, FACTORS, WEEKS = (0.3, 0.5), (2.0, 3.0), (1, 2, 4)


def mw(sp, wp, sn, wn):
    """가중 Mann–Whitney: Σ wp·wn·[sp > sn + ½(sp = sn)] / (Σwp·Σwn)."""
    o = np.argsort(sn)
    sn, wn = sn[o], wn[o]
    cw = np.concatenate([[0], np.cumsum(wn)])
    lo = np.searchsorted(sn, sp, side="left")
    hi = np.searchsorted(sn, sp, side="right")
    num = (wp * (cw[lo] + 0.5 * (cw[hi] - cw[lo]))).sum()
    return float(num / (wp.sum() * wn.sum()))


def cross_auc(score, p, g):
    a, b = g, ~g
    n1 = mw(score[a], p[a], score[b], 1 - p[b])
    n2 = mw(score[b], p[b], score[a], 1 - p[a])
    w1 = p[a].sum() * (1 - p[b]).sum()
    w2 = p[b].sum() * (1 - p[a]).sum()
    return (n1 * w1 + n2 * w2) / (w1 + w2)


def hhat_mix(ell, logC, dC):
    """ĥ(ℓ) = E[log T | T ≤ C] , 창 안 건마다 (log C_j, d_j), log T = ℓ + d_j + σε."""
    out = np.empty(len(ell))
    for i0 in range(0, len(ell), 400):
        L = ell[i0:i0 + 400, None]
        a = (logC[None, :] - L - dC[None, :]) / SIG
        Fa = norm.cdf(a)
        lam = norm.pdf(a) / np.maximum(Fa, 1e-300)
        out[i0:i0 + 400] = (Fa * (L + dC[None, :] - SIG * lam)).sum(1) / Fa.sum(1)
    return out


def pick_any(X, target, col="customer_region"):
    """가장 큰 지역도 포함해 비중이 target 에 가장 가까운 지역 조합(34번 pick_affected 는 가장 큰 지역을 빼서 약 0.32 가 상한)."""
    from itertools import combinations
    share = X[col].astype(str).value_counts(normalize=True)
    best, chosen = 9, []
    for k in range(1, len(share) + 1):
        for comb in combinations(share.index, k):
            gap = abs(share[list(comb)].sum() - target)
            if gap < best:
                best, chosen = gap, list(comb)
    return chosen, float(share[chosen].sum())


def setup():
    df, X, t, real_T, promised = rq1.load()
    mu = rq1.fit_generator(X, real_T, t)
    e = float(np.median(promised))
    t0 = (rq1.T0 - pd.Timestamp("2018-01-01")).days
    groups = {}
    for sh in SHARES:
        regions, got = p34.pick_affected(X, target=sh) if sh < 0.4 else pick_any(X, sh)
        groups[sh] = (X["customer_region"].astype(str).isin(regions).to_numpy(), got)
    return X, t, mu, e, t0, groups


def pop():
    X, t, mu, e, t0, groups = setup()
    rows = []
    for sh, (aff, got) in groups.items():
        for wk in WEEKS:
            tau_d = t0 + 7 * wk
            win = (t >= tau_d - W) & (t < tau_d)
            te = (t >= tau_d) & (t < tau_d + 7)
            C = (tau_d - t[win]).clip(min=1e-3)
            rng = np.random.default_rng(0)
            sub = rng.choice(win.sum(), min(3000, win.sum()), replace=False)  # ĥ 계산용 창 표본
            res = {}
            for fac in (1.0,) + FACTORS:
                d_all = np.log(u.ramp(14.0)(t, t0, fac))
                d_all = np.where(aff, d_all, 0.0)
                ell = mu[te]
                g = aff[te]
                d_te = d_all[te]
                p = norm.sf((np.log(e) - ell - d_te) / SIG)
                dw = d_all[win]
                s_true = ell + d_te
                s_cens = ell + np.where(g, dw[aff[win]].mean(), dw[~aff[win]].mean())
                h = np.empty(len(ell))
                for gg in (True, False):
                    m_w = aff[win] == gg
                    idx = sub[m_w[sub]]
                    h[g == gg] = hhat_mix(ell[g == gg], np.log(C[idx]), dw[idx])
                res[fac] = dict(true=cross_auc(s_true, p, g), cens=cross_auc(s_cens, p, g), closed=cross_auc(h, p, g),
                                overall_true=None)
            for fac in FACTORS:
                dd = (res[fac]["cens"] - res[fac]["closed"]) - (res[1.0]["cens"] - res[1.0]["closed"])
                rows.append(dict(share=sh, share_got=got, factor=fac, weeks=wk, cross_true=res[fac]["true"],
                                 cross_cens=res[fac]["cens"], cross_closed=res[fac]["closed"],
                                 base_cens_minus_closed=res[1.0]["cens"] - res[1.0]["closed"], did=dd))
                print(rows[-1], flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "outputs/e6_prop2_pop.csv", index=False)
    print(out.round(4).to_string(index=False))


def exp(seeds=range(20), out=ROOT / "outputs/e6_prop2_exp.csv"):
    X, t, mu, e, t0, groups = setup()
    u.protocol()
    rows = pd.read_csv(out).to_dict("records") if Path(out).exists() else []
    done = {(r["share"], r["factor"], r["weeks"], r["seed"]) for r in rows}
    T0 = time.time()
    e_all = np.full(len(t), e)
    for sh, (aff, got) in groups.items():
        for fac in (1.0,) + FACTORS:
            for wk in WEEKS:
                for seed in seeds:
                    if (sh, fac, wk, seed) in done:
                        continue
                    rng = np.random.default_rng(seed)
                    dr = np.where(aff, u.ramp(14.0)(t, t0, fac), 1.0)
                    T = np.exp(mu + np.log(dr) + SIG * rng.standard_normal(len(t)))
                    y = (T > e).astype(int)
                    tau_d = t0 + 7 * wk
                    win = (t >= tau_d - W) & (t < tau_d)
                    te = (t >= tau_d) & (t < tau_d + 7)
                    C = tau_d - t
                    arr = win & (T <= C)
                    lo = np.where(T[win] <= C[win], T[win], C[win]).clip(min=0.01)
                    hi = np.where(T[win] <= C[win], T[win], np.inf)
                    pc = rq1.aft_fit_predict(X[win], lo, hi, X[te], e_all[te], seed=seed)
                    pa = rq1.aft_fit_predict(X[arr], T[arr], T[arr], X[te], e_all[te], seed=seed)
                    yt, g = y[te], aff[te]
                    one = np.ones(len(yt))
                    rows.append(dict(share=sh, factor=fac, weeks=wk, seed=seed, late_rate=float(yt.mean()),
                                     cross_cens=cross_auc(pc, yt.astype(float), g), cross_arr=cross_auc(pa, yt.astype(float), g)))
                    pd.DataFrame(rows).to_csv(out, index=False)
                print(f"share={sh} factor={fac} weeks={wk} ({time.time()-T0:.0f}s)", flush=True)


if __name__ == "__main__":
    {"pop": pop, "exp": exp}[sys.argv[1]]()
