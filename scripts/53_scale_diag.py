# 구버전 진단: 이 스크립트의 결과는 논문에 쓰지 않는다. 같은 실험을 통일 프로토콜(시작점 = 관측 중앙값, 척도 = 참 σ)로
# 다시 돌린 scripts/55_semisynthetic_unified.py 가 대체한다(Table 8, 6.7, 6.8절). 6.8절은 시작점 민감성의 예로만 이 결과를 인용한다.
"""균일 드리프트가 클 때(δ = 3) 중도절단의 순위 이득이 음수로 바뀌는 원인 진단 (사전 등록 외).

보조정리 1(c): AFT 척도를 참값과 다르게 고정하면 중도절단 우도의 위치 목표가 중도절단 비율에 따라 치우친다.
위상도(5.2절)는 학습 척도 AFT_SCALE = 1.0(참 σ = 0.45 의 약 2.2배)을 썼다. 같은 생성기에서 척도를 참값 0.45 로
고정했을 때 ΔAUC(censored − arrived)가 어떻게 바뀌는지 본다. 시작점 규칙은 위상도와 같다(AFT_BASE = "none").

실행: python scripts/53_scale_diag.py outputs/scale_diag.csv
"""
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("ic", HERE / "51_informative_censoring.py")
ic = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ic)
rq1, p34 = ic.rq1, ic.p34


def main(out, seeds=(0, 1, 2, 3, 4), skip=None):
    rq1.AFT_BASE = "none"
    # 이 진단에는 확정 표본 분류기가 필요 없으므로 계산을 건너뛴다(결과 열은 0.5 상수).
    rq1.clf_fit_predict = lambda Xtr, ytr, Xte, w=None, seed=0: np.full(len(Xte), 0.5)
    done = set()
    if skip:
        k = pd.read_csv(skip)
        done = set(zip(k.scale_rule, k.scenario, k.delta))
    df, X, t, real_T, promised = rq1.load()
    mu = rq1.fit_generator(X, real_T, t)
    regions, _ = p34.pick_affected(X)
    aff = X["customer_region"].astype(str).isin(regions).to_numpy()
    rows, t0 = [], time.time()
    for scale_name, scale, sig_from in (("phase_default", 1.0, "resid"), ("true_sigma", rq1.SIGMA, "scale")):
        rq1.AFT_SCALE, rq1.SIGMA_FROM = scale, sig_from
        for scen, delta, mask in (("uniform", 1.0, None), ("uniform", 3.0, None), ("regional", 3.0, aff)):
            if (scale_name, scen, delta) in done:
                continue
            for seed in seeds:
                for r in ic.cell(X, t, mu, promised, delta, seed, 0.0, mask):
                    rows.append({**r, "scale_rule": scale_name, "scenario": scen, "delta": delta, "seed": seed})
            print(f"{scale_name} {scen} δ={delta} ({time.time()-t0:.0f}s)", flush=True)
            pd.DataFrame(rows).to_csv(out, index=False)


if __name__ == "__main__":
    main(sys.argv[1], skip=sys.argv[2] if len(sys.argv) > 2 else None)
