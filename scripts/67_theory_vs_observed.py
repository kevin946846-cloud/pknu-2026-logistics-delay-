"""E3: 따름정리 3.1 의 예측 이득 대 반합성 관측 이득, 정리 1 의 반합성 정량 검정 (docs/plan_E3_E8.md).

1) 무드리프트(δ = 1) 반합성에서 테스트 건마다 참 점수 ℓ − log e 와 완료 건 점수 ĥ(ℓ) − log e 의 모집단 AUC 차.
   ĥ(ℓ) = E[log T | ℓ, T ≤ C], C 는 (i) U(0, W], (ii) 판단 시점 학습 창 건들의 실제 경과.
   모집단 AUC 는 라벨 대신 p_i = P(Y=1|x_i) 를 양성 가중, 1 − p_i 를 음성 가중으로 쓴 AUC.
2) 정리 1: 같은 반합성(무드리프트)에서 K 분류기와 mature 분류기의 평균 예측 비를 참 F_x 로 계산한 예측 비와 비교.

사용: python scripts/67_theory_vs_observed.py  →  outputs/e3_theory_vs_observed.csv, outputs/e3_theorem1_semi.csv
"""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
spec = importlib.util.spec_from_file_location("rq1", HERE / "30_rq1_semisynthetic.py")
rq1 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rq1)
SIG, W = rq1.SIGMA, float(rq1.W_DAYS)


def weighted_auc(score, p):
    """양성 가중 p, 음성 가중 1 − p 인 AUC (동점은 절반)."""
    o = np.argsort(score, kind="mergesort")
    s, pp = score[o], p[o]
    neg = 1 - pp
    # 같은 점수 묶음 처리
    uniq, start = np.unique(s, return_index=True)
    pos_g = np.add.reduceat(pp, start)
    neg_g = np.add.reduceat(neg, start)
    cum_neg_before = np.concatenate([[0], np.cumsum(neg_g)[:-1]])
    num = (pos_g * (cum_neg_before + 0.5 * neg_g)).sum()
    return float(num / (pp.sum() * neg.sum()))


def hhat_grid(L, cs, wts):
    """경과 표본 cs(가중 wts)에서 ĥ(ℓ) = E[log T | ℓ, T ≤ C] 를 격자 L 위에서 계산."""
    a = (np.log(cs)[None, :] - L[:, None]) / SIG
    w = norm.cdf(a) * wts[None, :]
    lam = norm.pdf(a) / np.maximum(norm.cdf(a), 1e-300)
    return (w * (L[:, None] - SIG * lam)).sum(1) / w.sum(1)


def main():
    df, X, t, real_T, promised = rq1.load()
    mu = rq1.fit_generator(X, real_T, t)
    obs = pd.read_csv(ROOT / "results/followup/semi_unified_phase.csv") if (ROOT / "results/followup/semi_unified_phase.csv").exists() \
        else pd.read_csv(ROOT / "outputs/semi_unified_phase.csv")
    obs = obs[(obs.drift == "uniform") & (obs.delta == 1.0)]
    piv = obs.pivot_table(index=["s", "seed", "tau"], columns="model", values="auc")
    g_obs = (piv["censored"] - piv["arrived"]).groupby(level=["s", "seed"]).mean()
    rows = []
    cs_unif = (np.arange(4000) + 0.5) / 4000 * W
    for s in (0.5, 1.0, 1.5):
        for tau in rq1.TAUS:
            tau_d = (tau - pd.Timestamp("2018-01-01")).days
            te = (t >= tau_d) & (t < tau_d + 7)
            win = (t >= tau_d - W) & (t < tau_d)
            ell = mu[te] + np.log(s)
            loge = np.log(s * promised[te])
            p = norm.sf((loge - ell) / SIG)
            L = np.linspace(ell.min() - 0.05, ell.max() + 0.05, 600)
            C_emp = np.sort((tau_d - t[win]).clip(min=1e-3))
            # 실제 경과는 접수 시각 분포; 4000 개 분위로 줄여 계산
            C_q = np.quantile(C_emp, (np.arange(4000) + 0.5) / 4000)
            for cname, cs in (("uniform", cs_unif), ("empirical", C_q)):
                H = np.interp(ell, L, hhat_grid(L, cs, np.ones(len(cs))))
                rows.append(dict(s=s, tau=tau.date().isoformat(), C_dist=cname, n_test=int(te.sum()), late_rate=float(p.mean()),
                                 auc_true=weighted_auc(ell - loge, p), auc_closed=weighted_auc(H - loge, p)))
    r = pd.DataFrame(rows)
    r["pred_gain"] = r.auc_true - r.auc_closed
    summ = r.groupby(["s", "C_dist"]).pred_gain.mean().unstack()
    summ["obs_gain"] = g_obs.groupby(level="s").mean()
    rng = np.random.default_rng(0)
    lo, hi = [], []
    for s in summ.index:
        v = g_obs.loc[s].to_numpy()
        bs = [rng.choice(v, len(v)).mean() for _ in range(4000)]
        lo.append(np.quantile(bs, 0.025)), hi.append(np.quantile(bs, 0.975))
    summ["obs_lo"], summ["obs_hi"] = lo, hi
    summ["ratio_empirical"] = summ.empirical / summ.obs_gain
    summ["ratio_uniform"] = summ.uniform / summ.obs_gain
    summ = summ.reset_index()
    summ.to_csv(ROOT / "outputs/e3_theory_vs_observed.csv", index=False)
    r.to_csv(ROOT / "outputs/e3_theory_vs_observed_by_tau.csv", index=False)
    print(summ.round(4).to_string(index=False))


def theorem1_semi(seeds=range(5)):
    """정리 1: 무드리프트 반합성에서 K 분류기 / mature 분류기 평균 예측 비 대 참 F_x 로 계산한 예측 비."""
    df, X, t, real_T, promised = rq1.load()
    mu = rq1.fit_generator(X, real_T, t)
    rows = []
    for s in (0.5, 1.0, 1.5):
        e = s * promised
        for seed in seeds:
            rng = np.random.default_rng(seed)
            T = np.exp(mu + np.log(s) + SIG * rng.standard_normal(len(t)))
            y = (T > e).astype(int)
            for tau in rq1.TAUS:
                tau_d = (tau - pd.Timestamp("2018-01-01")).days
                win = (t >= tau_d - W) & (t < tau_d)
                te = (t >= tau_d) & (t < tau_d + 7)
                C = tau_d - t
                known = win & ((T <= C) | (e <= C))
                mature = win & (e <= C)
                pK = rq1.clf_fit_predict(X[known], y[known], X[te], seed=seed)
                pM = rq1.clf_fit_predict(X[mature], y[mature], X[te], seed=seed)
                pO = rq1.clf_fit_predict(X[win], y[win], X[te], seed=seed)  # 모든 라벨을 아는 경우(참고)
                ell, et = mu[te] + np.log(s), e[te]
                p = norm.sf((np.log(et) - ell) / SIG)
                Cw = np.sort(C[win].clip(min=1e-3))
                Cq = np.quantile(Cw, (np.arange(2000) + 0.5) / 2000)
                Fx = norm.cdf((np.log(Cq)[None, :] - ell[:, None]) / SIG)  # n_test × 2000
                before = Cq[None, :] < et[:, None]
                PCge = 1 - before.mean(1)
                EF = (Fx * before).mean(1)
                r = PCge / (PCge + EF)
                rows.append(dict(s=s, seed=seed, tau=tau.date().isoformat(), late_rate=float(y[te].mean()),
                                 pcoc_K=float(pK.mean() / y[te].mean()), pcoc_mature=float(pM.mean() / y[te].mean()), pcoc_oracle=float(pO.mean() / y[te].mean()),
                                 ratio_obs=float(pK.mean() / pM.mean()), ratio_pred=float((r * p).sum() / p.sum()),
                                 ratio_pred_on_mature=float((r * pM).sum() / pM.sum())))
                print(rows[-1], flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "outputs/e3_theorem1_semi.csv", index=False)
    print(out.groupby("s")[["pcoc_oracle", "pcoc_K", "pcoc_mature", "ratio_obs", "ratio_pred"]].mean().round(3))


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "thm1":
        theorem1_semi()
    else:
        main()
