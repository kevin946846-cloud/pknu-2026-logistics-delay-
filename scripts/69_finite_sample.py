"""E4: 공통 약속 기간·무드리프트에서 남는 censored − arrived 이득이 표본이 커지면 사라지는가 (docs/plan_E3_E8.md).

공통 약속 기간(관측 약속 기간 중앙값), δ = 1, s = 1, 시작점·척도는 55번 통일 규칙.
학습 창 표본 배수 m: 창 안 피처 행(접수 시각 포함)을 m 배 복원 추출하고 잡음은 새로 뽑는다. 테스트 집합은 원래 크기.
모형: censored AFT, arrived AFT, arrived_matched(완료 건 수를 censored 학습 건수와 같게 맞춘 arrived AFT).

사용: python scripts/69_finite_sample.py 출력.csv [배수 ...]   (이어 돌리기 가능)
"""
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("rq1", HERE / "30_rq1_semisynthetic.py")
rq1 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rq1)
rq1.AFT_BASE, rq1.AFT_SCALE, rq1.SIGMA_FROM = "obs_median", rq1.SIGMA, "scale"
SIG = rq1.SIGMA
# PERMUTE_T=1 (사후 점검): 창 안에서 접수 시각을 피처와 무관하게 섞어, 피처가 경과 시간의 대리 변수가 되는 경로를 끊는다
import os
PERMUTE = os.environ.get("PERMUTE_T") == "1"


def run(out, mults, seeds=range(20)):
    df, X, t, real_T, promised = rq1.load()
    mu = rq1.fit_generator(X, real_T, t)
    e_all = np.full(len(t), float(np.median(promised)))
    rows = pd.read_csv(out).to_dict("records") if Path(out).exists() else []
    done = {(r["mult"], r["seed"]) for r in rows}
    t0 = time.time()
    for m in mults:
        for seed in seeds:
            if (m, seed) in done:
                continue
            rng = np.random.default_rng(1000 * seed + int(m * 10))
            for tau in rq1.TAUS:
                tau_d = (tau - pd.Timestamp("2018-01-01")).days
                win_idx = np.where((t >= tau_d - rq1.W_DAYS) & (t < tau_d))[0]
                te = (t >= tau_d) & (t < tau_d + 7)
                T_te = np.exp(mu[te] + SIG * rng.standard_normal(te.sum()))
                y_te = (T_te > e_all[te]).astype(int)
                n = int(round(m * len(win_idx)))
                idx = rng.choice(win_idx, n, replace=True)
                T = np.exp(mu[idx] + SIG * rng.standard_normal(n))
                C = tau_d - (t[rng.permutation(idx)] if PERMUTE else t[idx])
                closed = T <= C
                lo = np.where(closed, T, C).clip(min=0.01)
                hi = np.where(closed, T, np.inf)
                Xw = X.iloc[idx].reset_index(drop=True)
                p_c = rq1.aft_fit_predict(Xw, lo, hi, X[te], e_all[te], seed=seed)
                p_a = rq1.aft_fit_predict(Xw[closed], T[closed], T[closed], X[te], e_all[te], seed=seed)
                # 표본 수 맞춤: 같은 창 분포에서 더 뽑아 완료 건 수를 n 으로
                need = n
                idx2 = rng.choice(win_idx, int(np.ceil(need / max(closed.mean(), 0.05) * 1.1)), replace=True)
                T2 = np.exp(mu[idx2] + SIG * rng.standard_normal(len(idx2)))
                c2 = T2 <= (tau_d - (t[rng.permutation(idx2)] if PERMUTE else t[idx2]))
                sel = np.where(c2)[0][:need]
                X2 = X.iloc[idx2[sel]].reset_index(drop=True)
                p_m = rq1.aft_fit_predict(X2, T2[sel], T2[sel], X[te], e_all[te], seed=seed)
                for k, p in (("censored", p_c), ("arrived", p_a), ("arrived_matched", p_m)):
                    rows.append(dict(mult=m, seed=seed, tau=tau.date().isoformat(), model=k, n_train=n if k != "arrived" else int(closed.sum()),
                                     n_matched=len(sel), auc=roc_auc_score(y_te, p), late_rate=float(y_te.mean())))
            pd.DataFrame(rows).to_csv(out, index=False)
            print(f"mult={m} seed={seed} n={n} ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    args = sys.argv[2:]
    seeds = range(int(os.environ.get("N_SEEDS", 20)))
    run(sys.argv[1], [float(x) for x in args] or [0.5, 1.0, 2.0, 4.0, 8.0], seeds=seeds)
