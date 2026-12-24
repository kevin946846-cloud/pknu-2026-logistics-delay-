# 구버전 진단: 이 스크립트의 결과는 논문에 쓰지 않는다. 같은 실험을 통일 프로토콜(시작점 = 관측 중앙값, 척도 = 참 σ)로
# 다시 돌린 scripts/55_semisynthetic_unified.py 가 대체한다(Table 8, 6.7, 6.8절). 6.8절은 시작점 민감성의 예로만 이 결과를 인용한다.
"""가정 위반 스트레스 테스트 (반합성, 사전 등록 외).

정리 1~3 은 (i) 드리프트가 서서히 오고, (ii) 소요시간의 로그 분포가 AFT 가 가정한 모양(정규)이라는 조건에서
유도·검증했다. 여기서는 그 조건을 하나씩 깨고 중도절단 학습(survival)과 완료 건 학습(survival_complete),
확정 건 분류(known)의 차이가 유지되는지 본다.

시나리오 (모두 s = 1.0, 시드 5개, 판단 시점 4개, AFT 시작점 = 관측 중앙값):
- base:     14일에 걸친 선형 드리프트, 정규 잡음 (본 실험과 같음)
- abrupt:   하루 만에 드리프트가 오는 급변
- skewed:   잡음을 1월 실제 잔차 재표집(치우친 분포)으로 → AFT 분포 가정 오지정
- abrupt_regional: 급변 + 일부 지역(약 30%)에만 드리프트
"""
from __future__ import annotations

import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("rq1", HERE / "30_rq1_semisynthetic.py")
rq1 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rq1)
spec34 = importlib.util.spec_from_file_location("p34", HERE / "34_rq1_hetero_drift.py")
p34 = importlib.util.module_from_spec(spec34)
spec34.loader.exec_module(p34)


def ramp_drift(days):
    def f(tdays, t0_days, delta):
        r = np.clip((tdays - t0_days) / days, 0, 1)
        return 1.0 + (delta - 1.0) * r
    return f


def main(out, deltas=(1.0, 1.5, 2.0), seeds=(0, 1, 2, 3, 4)):
    rq1.AFT_BASE = "obs_median"
    df, X, t, real_T, promised = rq1.load()
    mu = rq1.fit_generator(X, real_T, t)
    pre = t < 31
    resid = np.log(real_T[pre]) - mu[pre]
    resid = resid - np.median(resid)
    regions, _ = p34.pick_affected(X)
    aff = X["customer_region"].astype(str).isin(regions).to_numpy()
    scen = {
        "base": (ramp_drift(14.0), "normal", None),
        "abrupt": (ramp_drift(1.0), "normal", None),
        "skewed": (ramp_drift(14.0), "resid", None),
        "abrupt_regional": (ramp_drift(1.0), "normal", aff),
    }
    rows, t0 = [], time.time()
    for name, (dr, noise, mask) in scen.items():
        if mask is None:
            rq1.drift = dr
        else:
            rq1.drift = (lambda d_: (lambda tt, s0, de: np.where(mask, d_(tt, s0, de), 1.0)))(dr)
        for delta in deltas:
            for seed in seeds:
                for r in rq1.run_cell(X, t, mu, promised, delta, 1.0, seed, noise=noise, resid=resid):
                    rows.append({**r, "scenario": name})
            print(f"{name} delta={delta} ({time.time()-t0:.0f}s)", flush=True)
            pd.DataFrame(rows).to_csv(out, index=False)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    main(sys.argv[1])
