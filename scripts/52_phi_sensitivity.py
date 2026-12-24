"""개입 효과 φ 의 민감도 (6.5절 보강, 사전 등록 외).

44_cost_sim.py 가 만든 예측 파일(pred_boston.parquet, pred_lade.parquet)을 읽어
  (1) 균일 φ ∈ {0.2, 0.35, 0.5, 0.65, 0.8, 1.0}
  (2) 이질적 φ: 의사결정자는 평균 φ̄ 를 쓰지만 실제 효과는 건마다 다르다.
      위험할수록 막기 어려움: φ_i = φ̄ · (1.5 − r_i),  위험할수록 막기 쉬움: φ_i = φ̄ · (0.5 + r_i)
      r_i 는 판단 시점 안에서 기준 점수(known 분류기 예측)의 백분위로, 모든 모형에 같게 적용한다.
에서 확률 임계 정책(φ̄·p > c)과 예산 정책(상위 10%)의 절감률을 계산한다.

실행: python scripts/52_phi_sensitivity.py pred.parquet out.csv censored,arrived,known[,...]
"""
import sys

import numpy as np
import pandas as pd


def cost(y, act, phi_i, c):
    return (c * act + y * (1 - phi_i * act)).mean()


def main(pred, out, models, cs=(0.05, 0.1, 0.2), phis=(0.2, 0.35, 0.5, 0.65, 0.8, 1.0)):
    rows = []
    for (data, tau), g in pred.groupby(["data", "tau"]):
        y = g.y.to_numpy()
        if y.mean() == 0:
            continue
        r = g["known"].rank(pct=True).to_numpy()
        for phi in phis:
            for het, phi_i in (("uniform", np.full(len(y), phi)), ("harder_if_risky", phi * (1.5 - r)),
                               ("easier_if_risky", phi * (0.5 + r))):
                phi_i = np.clip(phi_i, 0, 1)
                for c in cs:
                    for m in models:
                        p = g[m].to_numpy()
                        act_t = phi * p > c
                        k = int(round(0.10 * len(y)))
                        act_b = np.zeros(len(y), bool)
                        act_b[np.argsort(-p, kind="stable")[:k]] = True
                        for pol, act in (("threshold", act_t), ("budget10pct", act_b)):
                            rows.append(dict(data=data, tau=tau, phi=phi, het=het, c=c, model=m, policy=pol,
                                             saving=1 - cost(y, act, phi_i, c) / y.mean()))
    r = pd.DataFrame(rows)
    r.to_csv(out, index=False)
    return r


if __name__ == "__main__":
    main(pd.read_parquet(sys.argv[1]), sys.argv[2], sys.argv[3].split(","))
