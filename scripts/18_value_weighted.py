"""금액 가중 지연 노출 기준 점검: 단순 금액 정렬(VALUE_ONLY)을 ML이 이기는가 (B 물류 인계 직후, 3월).

    python scripts/18_value_weighted.py      # 약 1분 (02_train_evaluate.py 의 predictions_B.csv 필요)

Li (2026, arXiv:2607.18573)는 Olist에서 '예측 지연 심각도 × 금액' 정렬이 금액 상위 정렬(VALUE_ONLY)을 넘지 못했다고
보고했다 (상위 10%, −4.87%p). 같은 질문을 우리 모델로 확인한다.
- 노출 = max(0, 지연 일수) × (상품 금액 + 운임). 매주 그 주 물류 인계 주문 중 상위 K%를 점검 (본문과 같은 4개 주).
- 포착률 = 점검 대상의 노출 합 / 전체 노출 합. 차이의 95% 구간은 날짜 블록 부트스트랩 1,000회.
- 정렬 기준: 무작위, VALUE_ONLY, 경로 규칙, 앙상블(건수 순위, 본문), 생존 확률 × 금액, 앙상블 주별 백분위 × 금액.
출력: outputs/value_weighted_capture.csv, value_weighted_gate.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config  # noqa: E402
from src.data import add_label, load_raw  # noqa: E402
from src.validation import period_mask  # noqa: E402

N_BOOT = 1000
KS = (0.05, 0.10, 0.20)


def capture(score, metric, week, idx=None, k=0.10):
    if idx is not None:
        score, metric, week = score[idx], metric[idx], week[idx]
    got = tot = 0.0
    for w in np.unique(week):
        m = week == w
        n = int(np.ceil(k * m.sum()))
        got += metric[m][np.argsort(-score[m], kind="stable")[:n]].sum()
        tot += metric[m].sum()
    return got / tot


def main():
    df = add_label(load_raw())
    o = df.loc[period_mask(df, config.TEST_START, config.TEST_END)].reset_index(drop=True)
    p = pd.read_csv(config.OUTPUT_DIR / "predictions_B.csv")
    assert (p["order_id"].values == o["order_id"].values).all()
    week = pd.cut(o["order_purchase_timestamp"], pd.to_datetime(config.WEEKLY_RETRAIN_STARTS[:-1] + [config.TEST_END]),
                  right=False).astype(str).values
    value = (o["price_total"] + o["freight_value_total"]).values
    exposure = np.clip(o["delay_days"].values, 0, None) * value
    late = o["is_late"].values.astype(float)
    rng = np.random.default_rng(config.SEED)
    rule = p["p_rule_lane_rate"].fillna(p["p_rule_lane_rate"].median()).values
    scores = {
        "무작위": rng.random(len(o)),
        "VALUE_ONLY (금액순)": value,
        "경로 규칙 × 금액": rule * value,
        "앙상블 (건수 순위, 본문)": p["p_ensemble"].values,
        "생존 확률 × 금액": p["p_survival_aft"].values * value,
        "앙상블 백분위 × 금액": pd.Series(p["p_ensemble"].values).groupby(week).rank(pct=True).values * value,
    }
    rows = []
    for name, s in scores.items():
        r = {"정렬 기준": name}
        for k in KS:
            r[f"노출 포착 상위{int(k * 100)}%"] = round(100 * capture(s, exposure, week, k=k), 1)
        r["지연 건수 포착 상위10%"] = round(100 * capture(s, late, week, k=0.10), 1)
        rows.append(r)
    cap = pd.DataFrame(rows)
    cap.to_csv(config.OUTPUT_DIR / "value_weighted_capture.csv", index=False)

    day = o["order_purchase_timestamp"].dt.normalize().values
    days = np.unique(day)
    by_day = {d: np.where(day == d)[0] for d in days}
    gate = []
    for name in ["생존 확률 × 금액", "앙상블 백분위 × 금액", "앙상블 (건수 순위, 본문)", "경로 규칙 × 금액"]:
        for k in KS:
            est = capture(scores[name], exposure, week, k=k) - capture(scores["VALUE_ONLY (금액순)"], exposure, week, k=k)
            boot = []
            for _ in range(N_BOOT):
                idx = np.concatenate([by_day[d] for d in rng.choice(days, len(days))])
                boot.append(capture(scores[name], exposure, week, idx, k) -
                            capture(scores["VALUE_ONLY (금액순)"], exposure, week, idx, k))
            lo, hi = np.percentile(boot, [2.5, 97.5])
            gate.append({"정렬 기준": name, "점검 비율": f"{int(k * 100)}%", "VALUE_ONLY 대비 %p": round(100 * est, 1),
                         "95% 하한": round(100 * lo, 1), "95% 상한": round(100 * hi, 1), "통과": bool(lo > 0)})
    g = pd.DataFrame(gate)
    g.to_csv(config.OUTPUT_DIR / "value_weighted_gate.csv", index=False)
    print(cap.to_string(index=False))
    print(g.to_string(index=False))


if __name__ == "__main__":
    main()
