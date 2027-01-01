"""허브 처리 용량 제약 민감도 (결선 보강, 14쪽 → 결선본 11쪽).

11_review_checks.py 의 '운송 평소 속도' 상한(B, 매주 상위 10%, 3월)은 점검 대상만 빨라지고
다른 주문은 그대로라고 가정한다. 허브가 막힌 상황에서는 우선 처리한 만큼 다른 주문이 밀릴 수 있다.

가정: 점검 대상이 당긴 운송 일수의 f(0, 25, 50, 100%)만큼을 같은 경로(판매자 주→고객 주)·같은 구매 주의
점검 대상이 아닌 주문이 떠안는다. 떠안는 방식 두 가지:
  - 고르게 분산: 밀린 일수를 그 그룹의 나머지 주문에 똑같이 나눈다 (낙관적).
  - 일부에 몰림: 당겨진 주문 수 × f 만큼의 다른 주문을 무작위로 골라, 그룹의 평균 당김 일수만큼 늦춘다
    (보수적, 200회 평균).
원래 정시였던 주문이 늦어져 예정일을 넘기면 '새 지연'. 순감소 = 막은 지연 − 새 지연.
조치 효과의 상한 계산이며 인과 추정이 아니다.

출력: outputs/capacity_sensitivity.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config  # noqa: E402
from src.data import add_label, load_raw  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "outputs"
OUT.mkdir(parents=True, exist_ok=True)
FRACS = [0.0, 0.25, 0.5, 1.0]
N_SIM = 200


def flag_top(pr, col, k=0.10):
    flag = np.zeros(len(pr), bool)
    for _, g in pr.groupby("week"):
        flag[g[col].sort_values(ascending=False).index[:max(1, int(round(len(g) * k)))]] = True
    return flag


def main():
    df = add_label(load_raw().copy())
    p = df["order_purchase_timestamp"]
    d = df[(p >= config.TEST_START) & (p < config.TEST_END)].reset_index(drop=True)
    pr = pd.read_csv(OUT / "predictions_B.csv")
    assert (pr["order_id"].values == d["order_id"].values).all()
    delay = (d["order_delivered_customer_date"].dt.normalize()
             - d["order_estimated_delivery_date"].dt.normalize()).dt.days.values
    transit = (d["order_delivered_customer_date"] - d["order_delivered_carrier_date"]).dt.total_seconds() / 86400
    lane = d["seller_states"].astype(str).str.split(r"[,|; ]").str[0] + "->" + d["customer_state"]
    wk = d["order_purchase_timestamp"].dt.to_period("W")
    cut = np.floor(np.clip(transit - transit.groupby([lane, wk]).transform("median"), 0, None)).values
    grp = (lane + "|" + wk.astype(str)).values
    rng = np.random.default_rng(config.SEED if hasattr(config, "SEED") else 42)

    rows = []
    for pol, col in [("앙상블", "p_ensemble"), ("무작위", "p_random")]:
        flag = flag_top(pr, col)
        rescued = int((flag & (delay >= 1) & (delay <= cut)).sum())
        for f in FRACS:
            new_even, new_conc = 0.0, 0.0
            for g in np.unique(grp[flag]):
                idx = np.where(grp == g)[0]
                fl, other = idx[flag[idx]], idx[~flag[idx]]
                saved = cut[fl].sum()
                if f == 0 or saved == 0 or len(other) == 0:
                    continue
                ok = other[delay[other] < 1]
                # 고르게 분산
                e = f * saved / len(other)
                new_even += int((delay[ok] + e >= 1).sum())
                # 일부에 몰림
                m = min(len(other), int(round(f * (cut[fl] > 0).sum())))
                if m == 0:
                    continue
                push = np.ceil(cut[fl][cut[fl] > 0].mean())
                hits = 0
                for _ in range(N_SIM):
                    pick = rng.choice(other, m, replace=False)
                    hits += int(((delay[pick] < 1) & (delay[pick] + push >= 1)).sum())
                new_conc += hits / N_SIM
            rows.append({"policy": pol, "displaced_share": f, "flagged": int(flag.sum()), "rescued": rescued,
                         "new_late_even": round(new_even, 1), "net_even": round(rescued - new_even, 1),
                         "new_late_concentrated": round(new_conc, 1), "net_concentrated": round(rescued - new_conc, 1)})
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "capacity_sensitivity.csv", index=False)
    print(res.to_string(index=False))


if __name__ == "__main__":
    main()
