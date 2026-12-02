"""원본 Olist 공개 데이터(2016-09 ~ 2018-10)로 대회 형식(17개 컬럼) 데이터를 재구성한다.

[외부 공개 데이터] Brazilian E-Commerce Public Dataset by Olist
  (Kaggle: olistbr/brazilian-ecommerce, CC BY-NC-SA 4.0). 대회 데이터의 원천과 같은 데이터셋이다.
배치 위치: data/external/olist/*.csv  (저장소에 포함하지 않음, scripts/00_fetch_olist.sh 참고)

용도는 두 가지다: (1) 미래 기간 검증(scripts/13_external_validation.py) — 대회 기간(2018-01~03) 이후의 처음 보는 기간에
최종 모델·설정을 그대로 적용한다. 같은 원천의 미래 기간이므로 다른 회사·환경의 독립 검증은 아니다.
(2) 리뷰·재구매 영향 추정(scripts/14_business_impact.py). 모델 선택·튜닝과 01~12 의 모든 수치는 대회 데이터만 쓴다.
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


def _read(name, **kw):
    return pd.read_csv(EXT_DIR / f"olist_{name}_dataset.csv", **kw)


def load_tables():
    t = {
        "orders": _read("orders", parse_dates=TS),
        "items": _read("order_items", parse_dates=["shipping_limit_date"]),
        "products": _read("products"),
        "sellers": _read("sellers"),
        "customers": _read("customers"),
    }
    t["translation"] = pd.read_csv(EXT_DIR / "product_category_name_translation.csv")
    return t


def _join_sorted_unique(s):
    vals = sorted({v for v in s if isinstance(v, str)})
    return "|".join(vals) if vals else np.nan


def build_competition_format(t, start="2018-01-01", end="2018-09-01"):
    """대회 CSV와 같은 17개 컬럼. 대상: 기간 내 배송 완료·날짜 결측 없는 주문 (대회 데이터와 같은 기준)."""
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
    ).reset_index()
    cust = t["customers"][["customer_id", "customer_state"]]
    df = o.merge(cust, on="customer_id", how="left").merge(agg, on="order_id", how="inner")
    return df[COMP_COLS].sort_values("order_purchase_timestamp").reset_index(drop=True)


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
