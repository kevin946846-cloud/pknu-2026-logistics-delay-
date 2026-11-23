"""원본 Olist 공개 데이터(2016-09 ~ 2018-10)로 대회 형식 데이터를 재구성하고, 대회 데이터에 없는
판매자 단위 정보를 '판단 시점 기준'으로 만든다.

데이터: Brazilian E-Commerce Public Dataset by Olist (Kaggle: olistbr/brazilian-ecommerce, CC BY-NC-SA 4.0)
배치 위치: data/external/olist/*.csv  (저장소에 포함하지 않음, scripts/00_fetch_olist.sh 참고)

⚠ 대회 규정에서 외부 데이터 사용 가능 여부를 확인할 것. 본 파이프라인(01~05)은 대회 데이터만 사용한다.
"""
import numpy as np
import pandas as pd

from . import config

EXT_DIR = config.ROOT / "data" / "external" / "olist"
TS = ["order_purchase_timestamp", "order_approved_at", "order_delivered_carrier_date",
      "order_delivered_customer_date", "order_estimated_delivery_date"]
COMP_COLS = ["order_id", "order_purchase_timestamp", "order_approved_at", "order_estimated_delivery_date",
             "customer_state", "order_item_count", "seller_count", "product_categories", "seller_states",
             "price_total", "freight_value_total", "product_weight_g_total", "product_length_cm_max",
             "product_height_cm_max", "product_width_cm_max", "order_delivered_carrier_date",
             "order_delivered_customer_date"]
DAY = np.timedelta64(1, "D")


def _read(name, **kw):
    return pd.read_csv(EXT_DIR / f"olist_{name}_dataset.csv", **kw)


def load_tables():
    t = {
        "orders": _read("orders", parse_dates=TS),
        "items": _read("order_items", parse_dates=["shipping_limit_date"]),
        "products": _read("products"),
        "sellers": _read("sellers"),
        "customers": _read("customers"),
        "payments": _read("order_payments"),
        "reviews": _read("order_reviews", parse_dates=["review_creation_date"]),
    }
    t["translation"] = pd.read_csv(EXT_DIR / "product_category_name_translation.csv")
    return t


def _join_sorted_unique(s):
    vals = sorted({v for v in s if isinstance(v, str)})
    return "|".join(vals) if vals else np.nan


def build_competition_format(t, start="2017-01-01", end="2018-09-01"):
    """대회 CSV와 같은 17개 컬럼 + 추가 원천 컬럼. 대상: 기간 내 배송 완료·날짜 결측 없는 주문."""
    o = t["orders"]
    o = o[(o["order_status"] == "delivered")
          & (o["order_purchase_timestamp"] >= start) & (o["order_purchase_timestamp"] < end)]
    o = o.dropna(subset=["order_approved_at", "order_delivered_carrier_date", "order_delivered_customer_date"])

    prod = t["products"].merge(t["translation"], on="product_category_name", how="left")
    # 번역표에 없는 분류(pc_gamer 등)는 원어 이름 사용 — 대회 데이터와 같은 처리
    prod["product_category_name_english"] = prod["product_category_name_english"].fillna(
        prod["product_category_name"])
    it = (t["items"].merge(prod, on="product_id", how="left")
          .merge(t["sellers"], on="seller_id", how="left"))
    it = it[it["order_id"].isin(o["order_id"])]
    agg = it.groupby("order_id").agg(
        order_item_count=("order_item_id", "size"),
        seller_count=("seller_id", "nunique"),
        product_categories=("product_category_name_english", _join_sorted_unique),
        seller_states=("seller_state", _join_sorted_unique),
        price_total=("price", "sum"),
        freight_value_total=("freight_value", "sum"),
        product_weight_g_total=("product_weight_g", "sum"),
        product_length_cm_max=("product_length_cm", "max"),
        product_height_cm_max=("product_height_cm", "max"),
        product_width_cm_max=("product_width_cm", "max"),
        # --- 대회 데이터에 없는 원천 정보 ---
        seller_ids=("seller_id", lambda s: "|".join(sorted(set(s)))),
        seller_cities=("seller_city", lambda s: "|".join(sorted(set(s.dropna())))),
        shipping_limit_max=("shipping_limit_date", "max"),
    ).reset_index()
    cust = t["customers"][["customer_id", "customer_state", "customer_city"]]
    pay = t["payments"].groupby("order_id").agg(
        pay_boleto=("payment_type", lambda s: int((s == "boleto").any())),
        pay_installments=("payment_installments", "max")).reset_index()
    df = (o.merge(cust, on="customer_id", how="left").merge(agg, on="order_id", how="inner")
          .merge(pay, on="order_id", how="left"))
    return df.sort_values("order_purchase_timestamp").reset_index(drop=True)


def verify_against_competition(df, comp):
    """재구성한 데이터가 대회 데이터를 정확히 재현하는지 컬럼별 일치율."""
    m = comp.merge(df[COMP_COLS], on="order_id", suffixes=("", "_ext"))
    out = {"competition_rows": len(comp), "matched_rows": len(m)}
    for c in COMP_COLS[1:]:
        a, b = m[c], m[c + "_ext"]
        if pd.api.types.is_numeric_dtype(a):
            eq = np.isclose(a.astype(float), b.astype(float), equal_nan=True)
        else:
            eq = (a == b) | (a.isna() & b.isna())
        out[c] = float(np.mean(eq))
    return out


# ---------------------------------------------------------------------------
# 판매자 이력 피처 (판단 시점 t 이전에 '그 시점에 알 수 있던' 다른 주문 정보만 사용)
# ---------------------------------------------------------------------------
def _cum_stats(ev_time, ev_val, q_time):
    order = np.argsort(ev_time)
    et, ev = ev_time[order], ev_val[order]
    cs = np.concatenate([[0.0], np.cumsum(ev)])
    k = np.searchsorted(et, q_time, side="left")  # 엄격히 t 이전
    return k.astype(float), cs[k]


def seller_history_features(df, decision_col, prior_strength=10.0):
    """주문-판매자 쌍마다 계산한 뒤, 주문 단위로는 '가장 위험한 판매자' 값을 취한다.

    이벤트 시각 (이 시각이 지나야 정보가 알려짐)
      주문 수      : 구매 시각
      인계 소요    : 인계 시각          (승인 → 인계 일수)
      운송 소요    : 수령 시각          (인계 → 수령 일수)
      지연 여부    : 예정일 다음날 0시  (예정일이 지나야 정시·지연 모두 확정 → 편향 없음)
    """
    pairs = df[["order_id", "seller_ids"]].assign(seller_id=df["seller_ids"].str.split("|")).explode("seller_id")
    cols = ["order_purchase_timestamp", "order_approved_at", "order_delivered_carrier_date",
            "order_delivered_customer_date", "order_estimated_delivery_date", "is_late"]
    pairs = pairs.join(df[cols], how="left")
    t = pairs[decision_col].values.astype("datetime64[ns]")
    purchase = pairs["order_purchase_timestamp"].values.astype("datetime64[ns]")
    carrier = pairs["order_delivered_carrier_date"].values.astype("datetime64[ns]")
    delivered = pairs["order_delivered_customer_date"].values.astype("datetime64[ns]")
    settle = (pairs["order_estimated_delivery_date"] + pd.Timedelta(days=1)).values.astype("datetime64[ns]")
    handover = (carrier - pairs["order_approved_at"].values.astype("datetime64[ns]")) / DAY
    transit = (delivered - carrier) / DAY
    late = pairs["is_late"].values.astype(float)

    res = {k: np.zeros(len(pairs)) for k in ["n", "ho_n", "ho_s", "tr_n", "tr_s", "lt_n", "lt_s"]}
    for _, idx in pairs.groupby("seller_id").indices.items():
        q = t[idx]
        res["n"][idx], _ = _cum_stats(purchase[idx], np.ones(len(idx)), q)
        res["ho_n"][idx], res["ho_s"][idx] = _cum_stats(carrier[idx], handover[idx], q)
        res["tr_n"][idx], res["tr_s"][idx] = _cum_stats(delivered[idx], transit[idx], q)
        res["lt_n"][idx], res["lt_s"][idx] = _cum_stats(settle[idx], late[idx], q)
    # 자기 자신 제외 (자기 이벤트가 판단 시점보다 앞선 드문 경우, 예: 인계<승인 자료 오류)
    self_n = (purchase < t).astype(float)
    self_ho = carrier < t
    self_tr = delivered < t
    self_lt = settle < t
    res["n"] -= self_n
    res["ho_n"] -= self_ho
    res["ho_s"] -= np.where(self_ho, handover, 0)
    res["tr_n"] -= self_tr
    res["tr_s"] -= np.where(self_tr, transit, 0)
    res["lt_n"] -= self_lt
    res["lt_s"] -= np.where(self_lt, late, 0)

    # 전체 평균 지연율(같은 시점 기준)로 수축 — 거래가 적은 판매자 보호
    glob = np.nanmean(late)
    feats = pd.DataFrame({
        "order_id": pairs["order_id"].values,
        "seller_prev_orders": res["n"],
        "seller_handover_mean": np.where(res["ho_n"] > 0, res["ho_s"] / np.maximum(res["ho_n"], 1), np.nan),
        "seller_transit_mean": np.where(res["tr_n"] > 0, res["tr_s"] / np.maximum(res["tr_n"], 1), np.nan),
        "seller_late_rate": (res["lt_s"] + prior_strength * glob) / (res["lt_n"] + prior_strength),
        "seller_settled_n": res["lt_n"],
    }, index=pairs.index)
    agg = feats.groupby("order_id").agg(
        seller_prev_orders=("seller_prev_orders", "min"), seller_handover_mean=("seller_handover_mean", "max"),
        seller_transit_mean=("seller_transit_mean", "max"), seller_late_rate=("seller_late_rate", "max"),
        seller_settled_n=("seller_settled_n", "min"))
    return agg.reindex(df["order_id"]).set_index(df.index)


def extra_order_features(df, scenario):
    """원천 데이터로만 만들 수 있는 주문 단위 피처 (모두 판단 시점에 알려진 정보)."""
    X = pd.DataFrame(index=df.index)
    p = df["order_purchase_timestamp"]
    X["shipping_limit_days"] = (df["shipping_limit_max"] - p).dt.total_seconds() / 86400  # 판매자 출고 기한
    X["same_city"] = [int(c in s.split("|")) if isinstance(s, str) else 0
                      for c, s in zip(df["customer_city"], df["seller_cities"])]
    X["pay_boleto"] = df["pay_boleto"].fillna(0)
    X["pay_installments"] = df["pay_installments"]
    if scenario == "B":
        # 인계가 출고 기한보다 늦었는가 (+ 늦음)
        X["handover_vs_limit_days"] = (
            df["order_delivered_carrier_date"] - df["shipping_limit_max"]).dt.total_seconds() / 86400
    return X


EXTRA_COLS = {
    "A": ["shipping_limit_days", "same_city", "pay_boleto", "pay_installments",
          "seller_prev_orders", "seller_handover_mean", "seller_transit_mean", "seller_late_rate",
          "seller_settled_n"],
}
EXTRA_COLS["B"] = EXTRA_COLS["A"] + ["handover_vs_limit_days"]
