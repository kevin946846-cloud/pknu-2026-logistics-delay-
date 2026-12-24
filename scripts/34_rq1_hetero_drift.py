"""명제 D(가설): 드리프트가 일부 지역에만 걸리면(이질적 드리프트) 같은 AFT 안에서도 중도절단이 순위를 올린다.

30~32번 생성기는 드리프트 m(t) 가 모든 주문에 같은 배율로 걸려, 같은 날 주문끼리의 순위는 드리프트와 무관했다.
실제 2018년 2~3월(카니발·트럭 운송 차질)은 지역별로 충격이 달랐다. 여기서는 고객 지역 일부(주문 비중 약 30%)에만
m(t) 를 적용한다. 그러면 '최근 주문 중 아직 안 온 주문'의 정보(중도절단)가 영향 지역을 알려 주므로
도착만 학습보다 순위가 좋아져야 한다. 32번 전략·지표를 그대로 쓴다.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("p32", HERE / "32_rq1_propC_hazard.py")
p32 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p32)
rq1 = p32.rq1

_base_drift = rq1.drift


def pick_affected(X, col="customer_region", target=0.3):
    share = X[col].astype(str).value_counts(normalize=True)
    best, best_gap, chosen = None, 9, []
    names = list(share.index[1:])  # 가장 큰 지역은 제외
    for k in range(1, len(names) + 1):
        from itertools import combinations
        for comb in combinations(names, k):
            gap = abs(share[list(comb)].sum() - target)
            if gap < best_gap:
                best_gap, chosen = gap, list(comb)
    return chosen, float(share[chosen].sum())


def main(out_name="rq1_hetero_raw.csv", **kw):
    df, X, t, real_T, promised = rq1.load()
    regions, sh = pick_affected(X)
    aff = X["customer_region"].astype(str).isin(regions).to_numpy()
    print(f"affected regions={regions} share={sh:.3f}", flush=True)
    p32.USE_T = False
    rq1.AFT_BASE = "obs_median"
    rq1.drift = lambda tt, t0, d: np.where(aff, _base_drift(tt, t0, d), 1.0) if len(tt) == len(aff) \
        else _base_drift(tt, t0, d)
    try:
        res = p32.main(out_name=out_name, **kw)
    finally:
        rq1.drift = _base_drift
    res["affected_share"] = sh
    res.to_csv(rq1.OUT / out_name, index=False)
    return res


if __name__ == "__main__":
    main(deltas=(1.5, 2.0, 3.0))
