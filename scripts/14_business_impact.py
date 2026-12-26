"""지연의 비즈니스 영향: 리뷰 점수와 재구매 (원본 Olist 공개 데이터의 리뷰·고객 테이블).

    bash scripts/00_fetch_olist.sh             # 원본 Olist 공개 데이터 (최초 1회)
    python scripts/14_business_impact.py       # 약 10초

[외부 공개 데이터] Brazilian E-Commerce Public Dataset by Olist (Kaggle olistbr/brazilian-ecommerce, CC BY-NC-SA 4.0)
- 대회 데이터에는 리뷰와 고객 식별자가 없다. 같은 원천의 리뷰(order_reviews)와 고객(customer_unique_id)을
  주문 ID로 붙여, 지연이 리뷰 점수와 재구매에 어떤 차이를 보이는지 기술적으로 비교한다. 모델 학습에는 쓰지 않는다.
- 비교는 (1) 전체, (2) 고객 주 × 구매 월 층 안에서의 차이(지역·시기 혼동 제거), (3) 지연 일수 구간별로 한다.
- 재구매: 2018-01~05에 첫 구매한 고객이 구매 후 90일 안에 다시 주문했는지 (데이터는 2018-10-17까지).
- 파일럿 규모: 리뷰 1~2점 비율을 주 지표로 할 때 필요한 그룹당 표본 (양측 5%, 검정력 80%).

출력: outputs/impact_review_by_delay.csv, impact_summary.json, impact_pilot.csv
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config  # noqa: E402
from src.data import add_label  # noqa: E402
from src.external import _read, load_tables  # noqa: E402

OUT = config.OUTPUT_DIR
OUT.mkdir(parents=True, exist_ok=True)
BINS = [-10_000, 0, 1, 3, 7, 14, 10_000]
LABELS = ["정시", "1일", "2~3일", "4~7일", "8~14일", "15일 이상"]


def n_per_group(p1, p2, alpha=0.05, power=0.80):
    za, zb = norm.ppf(1 - alpha / 2), norm.ppf(power)
    return int(np.ceil((za + zb) ** 2 * (p1 * (1 - p1) + p2 * (1 - p2)) / (p1 - p2) ** 2))


def stratified_gap(m, col):
    """고객 주 × 구매 월 층 안에서 (지연 − 정시) 차이를 지연 주문 수로 가중 평균."""
    g = m.groupby(["customer_state", "month", "is_late"])[col].agg(["mean", "size"]).unstack("is_late").dropna()
    w = g[("size", 1)]
    return float(((g[("mean", 1)] - g[("mean", 0)]) * w).sum() / w.sum()), int(w.sum())


def main():
    t = load_tables()
    o = t["orders"].merge(t["customers"][["customer_id", "customer_unique_id", "customer_state"]], on="customer_id")
    rv = _read("order_reviews", parse_dates=["review_creation_date", "review_answer_timestamp"])
    rv = rv.sort_values("review_answer_timestamp").groupby("order_id").last().reset_index()  # 주문당 최종 리뷰

    d = o[(o["order_status"] == "delivered") & (o["order_purchase_timestamp"] >= "2018-01-01")
          & (o["order_purchase_timestamp"] < "2018-09-01")]
    d = d.dropna(subset=["order_approved_at", "order_delivered_carrier_date", "order_delivered_customer_date"])
    d = add_label(d)  # 대회와 같은 라벨 정의 (수령 날짜 > 예정일)
    m = d.merge(rv[["order_id", "review_score", "review_creation_date"]], on="order_id", how="inner")
    m["bad"] = (m["review_score"] <= 2).astype(int)
    m["five"] = (m["review_score"] == 5).astype(int)
    m["month"] = m["order_purchase_timestamp"].dt.to_period("M").astype(str)
    m["bucket"] = pd.cut(m["delay_days"], BINS, labels=LABELS)
    m["review_before_delivery"] = m["review_creation_date"] < m["order_delivered_customer_date"].dt.normalize()

    summary = {"orders_with_review": int(len(m)), "orders_delivered": int(len(d))}
    for name, sub in {"2018-01~03 (대회 기간)": m[m["month"] <= "2018-03"], "2018-01~08": m}.items():
        late, ok = sub[sub["is_late"] == 1], sub[sub["is_late"] == 0]
        gs, n = stratified_gap(sub, "review_score")
        gb, _ = stratified_gap(sub, "bad")
        gf, _ = stratified_gap(sub, "five")
        summary[name] = {
            "orders": int(len(sub)), "late_orders": int(len(late)),
            "score_late": round(late["review_score"].mean(), 3), "score_on_time": round(ok["review_score"].mean(), 3),
            "bad_rate_late": round(late["bad"].mean(), 4), "bad_rate_on_time": round(ok["bad"].mean(), 4),
            "five_star_late": round((late["review_score"] == 5).mean(), 4),
            "five_star_on_time": round((ok["review_score"] == 5).mean(), 4),
            "stratified_score_gap": round(gs, 3), "stratified_bad_gap": round(gb, 4),
            "stratified_five_gap": round(gf, 4), "stratified_late_n": n,
            "late_review_before_delivery": round(late["review_before_delivery"].mean(), 4),
        }
    byb = (m.groupby("bucket", observed=True)
           .agg(orders=("bad", "size"), mean_score=("review_score", "mean"), bad_rate=("bad", "mean"),
                five_star=("review_score", lambda s: (s == 5).mean()))
           .round(4).reset_index())
    byb.to_csv(OUT / "impact_review_by_delay.csv", index=False)

    # 재구매: 2018-01~05 첫 구매 고객, 구매 후 90일 안 재주문 (취소·불가 제외)
    allo = o[~o["order_status"].isin(["canceled", "unavailable"])][["customer_unique_id", "order_purchase_timestamp"]]
    first_ever = allo.groupby("customer_unique_id")["order_purchase_timestamp"].min()
    f = d[d["order_purchase_timestamp"] < "2018-06-01"].sort_values("order_purchase_timestamp")
    f = f.drop_duplicates("customer_unique_id")
    f = f[f["customer_unique_id"].map(first_ever) >= f["order_purchase_timestamp"]]
    nxt = f[["customer_unique_id", "order_purchase_timestamp"]].merge(allo, on="customer_unique_id", suffixes=("", "_n"))
    nxt = nxt[(nxt["order_purchase_timestamp_n"] > nxt["order_purchase_timestamp"])
              & (nxt["order_purchase_timestamp_n"] <= nxt["order_purchase_timestamp"] + pd.Timedelta(90, unit="D"))]
    f["repurchase_90d"] = f["customer_unique_id"].isin(nxt["customer_unique_id"]).astype(int)
    rep = f.groupby("is_late")["repurchase_90d"].agg(["mean", "size"])
    p0, p1 = rep.loc[0, "mean"], rep.loc[1, "mean"]
    se = np.sqrt(p0 * (1 - p0) / rep.loc[0, "size"] + p1 * (1 - p1) / rep.loc[1, "size"])
    summary["repurchase_90d"] = {
        "first_time_customers": int(len(f)), "rate_on_time": round(p0, 4), "rate_late": round(p1, 4),
        "diff": round(p1 - p0, 4), "ci95": [round(p1 - p0 - 1.96 * se, 4), round(p1 - p0 + 1.96 * se, 4)],
        "min_detectable_diff_80pct": round(2.8 * se, 4),
    }

    # 파일럿 규모: 대회 3월 B 점검 목록 기준 (predictions_B.csv 가 있으면 권역별 주당 물량도)
    pred = OUT / "predictions_B.csv"
    if pred.exists() and config.RAW_PATH.exists():
        p = pd.read_csv(pred)
        comp = pd.read_csv(config.RAW_PATH, usecols=["order_id", "customer_state"])
        p = p.merge(comp, on="order_id")
        p["rank"] = p.groupby("week")["p_ensemble"].rank(pct=True, ascending=False)
        top = p[p["rank"] <= 0.20]
        wk = top.groupby(["week", "customer_state"]).agg(flagged=("is_late", "size"), late=("is_late", "sum"))
        per_state = wk.groupby("customer_state").mean().sort_values("flagged", ascending=False).round(1)
        summary["pilot_weekly_top20_by_state"] = per_state.head(5).to_dict(orient="index")
        summary["pilot_weekly_top20_all"] = top.groupby("week").agg(
            flagged=("is_late", "size"), late=("is_late", "sum")).mean().round(1).to_dict()
    # 그룹당 표본: 주 지표(지연율 50% → 45%), 보조 지표(점검 대상 전체의 1~2점 리뷰 비율, 5%p 감소)
    c = summary["2018-01~03 (대회 기간)"]
    late_share = summary.get("pilot_weekly_top20_all", {}).get("late", 0.5) / \
        summary.get("pilot_weekly_top20_all", {}).get("flagged", 1.0)
    bad_flagged = late_share * c["bad_rate_late"] + (1 - late_share) * c["bad_rate_on_time"]
    weekly = summary.get("pilot_weekly_top20_all", {}).get("flagged", np.nan)
    pilot = []
    for name, p1, p2 in [("점검 대상의 지연율 (주 지표)", 0.50, 0.45),
                         ("점검 대상의 1~2점 리뷰 비율 (보조 지표)", round(bad_flagged, 3), round(bad_flagged - 0.05, 3))]:
        n = n_per_group(p1, p2)
        pilot.append({"지표": name, "기준": p1, "목표": p2, "그룹당 표본": n,
                      "상위 20% 전 권역 기준 주 수": round(2 * n / weekly, 1)})
    pd.DataFrame(pilot).to_csv(OUT / "impact_pilot.csv", index=False)
    (OUT / "impact_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(byb.to_string(index=False))
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(pd.DataFrame(pilot).to_string(index=False))


if __name__ == "__main__":
    main()
