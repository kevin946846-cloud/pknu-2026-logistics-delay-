"""시점별 피처 생성.

예측 시점에 따라 사용할 수 있는 정보가 다르다 (과제 데이터 참고사항).
  - 시나리오 A (결제 승인 직후): 주문·상품·판매자·고객·예정일 정보만 사용
  - 시나리오 B (물류 인계 직후): A + 물류 파트너 인계 시각
  - 해당 주문의 order_delivered_customer_date 는 어떤 시나리오에서도 피처로 쓰지 않는다 (라벨 전용).
  - realtime=True 이면 판단 시점 이전에 결과가 확정된 '다른' 주문의 실적 피처를 추가한다 (src/realtime.py).
"""
import numpy as np
import pandas as pd

from . import config
from .realtime import known_outcome_features

CATEGORICAL_A = [
    "customer_state", "customer_region", "seller_state_main", "seller_region_main",
    "lane_region", "category_main",
]

NUMERIC_A = [
    # 주문 구성
    "order_item_count", "seller_count", "n_categories", "category_missing",
    "price_total", "freight_value_total", "freight_ratio", "price_per_item",
    "product_weight_g_total", "weight_per_item",
    "product_length_cm_max", "product_height_cm_max", "product_width_cm_max", "dim_sum_max",
    # 지리
    "same_state", "same_region", "distance_km", "multi_seller_state",
    # 시간 · 약속
    "approval_hours", "purchase_hour", "purchase_dow", "purchase_is_weekend",
    "promised_days", "promised_busdays", "holidays_in_window",
    # 운영 부하 (판단 시점까지 관측 가능한 과거 주문량)
    "orders_prev_7d", "orders_prev_7d_to_customer_state",
]

NUMERIC_B_EXTRA = [
    "handover_days", "handover_hours_from_purchase", "remaining_days_at_handover",
    "remaining_busdays_at_handover", "handover_share_of_window", "handover_dow",
]


def _haversine(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(a))


def _max_distance(customer_state, seller_states):
    c = config.STATE_COORDS.get(customer_state)
    if c is None:
        return np.nan
    dists = [
        _haversine(*c, *config.STATE_COORDS[s])
        for s in str(seller_states).split("|") if s in config.STATE_COORDS
    ]
    return max(dists) if dists else np.nan


def _busdays(start, end):
    holidays = np.array(config.BR_HOLIDAYS_2018, dtype="datetime64[D]")
    s = start.values.astype("datetime64[D]")
    e = end.values.astype("datetime64[D]")
    return np.busday_count(s, e, holidays=holidays)


def _rolling_count(ts: pd.Series, window="7D", groups: pd.Series | None = None):
    """각 주문 '이전' window 기간의 주문 수 (자기 자신 제외 → 미래 정보 누수 없음)."""
    frame = pd.DataFrame({"ts": ts.values, "one": 1, "g": groups.values if groups is not None else 0},
                         index=ts.index)
    out = pd.Series(0.0, index=ts.index)
    for _, sub in frame.groupby("g"):
        sub = sub.sort_values("ts")
        counts = sub.set_index("ts")["one"].rolling(window, closed="left").sum().fillna(0).values
        out.loc[sub.index] = counts
    return out


def build_features(df: pd.DataFrame, scenario: str = "A", realtime: bool = True) -> pd.DataFrame:
    assert scenario in {"A", "B"}
    X = pd.DataFrame(index=df.index)
    purchase = df["order_purchase_timestamp"]
    approved = df["order_approved_at"]
    estimated = df["order_estimated_delivery_date"]

    # --- 주문 구성 ---
    X["order_item_count"] = df["order_item_count"]
    X["seller_count"] = df["seller_count"]
    cats = df["product_categories"].fillna("")
    X["n_categories"] = cats.apply(lambda s: len([c for c in s.split("|") if c]))
    X["category_missing"] = df["product_categories"].isna().astype(int)
    X["category_main"] = cats.str.split("|").str[0].replace("", "unknown")
    X["price_total"] = df["price_total"]
    X["freight_value_total"] = df["freight_value_total"]
    X["freight_ratio"] = df["freight_value_total"] / df["price_total"].clip(lower=0.01)
    X["price_per_item"] = df["price_total"] / df["order_item_count"]
    X["product_weight_g_total"] = df["product_weight_g_total"]
    X["weight_per_item"] = df["product_weight_g_total"] / df["order_item_count"]
    for c in ["product_length_cm_max", "product_height_cm_max", "product_width_cm_max"]:
        X[c] = df[c]
    X["dim_sum_max"] = df[["product_length_cm_max", "product_height_cm_max", "product_width_cm_max"]].sum(axis=1)

    # --- 지리 ---
    seller_list = df["seller_states"].str.split("|")
    X["customer_state"] = df["customer_state"]
    X["customer_region"] = df["customer_state"].map(config.REGION)
    X["seller_state_main"] = seller_list.str[0]
    X["seller_region_main"] = X["seller_state_main"].map(config.REGION)
    X["lane_region"] = X["seller_region_main"].fillna("?") + "->" + X["customer_region"].fillna("?")
    X["same_state"] = [int(c in s) for c, s in zip(df["customer_state"], seller_list)]
    X["same_region"] = (X["seller_region_main"] == X["customer_region"]).astype(int)
    X["multi_seller_state"] = (seller_list.str.len() > 1).astype(int)
    X["distance_km"] = [_max_distance(c, s) for c, s in zip(df["customer_state"], df["seller_states"])]

    # --- 시간 · 약속 ---
    X["approval_hours"] = (approved - purchase).dt.total_seconds() / 3600
    X["purchase_hour"] = purchase.dt.hour
    X["purchase_dow"] = purchase.dt.dayofweek
    X["purchase_is_weekend"] = (X["purchase_dow"] >= 5).astype(int)
    X["promised_days"] = (estimated - purchase.dt.normalize()).dt.days
    X["promised_busdays"] = _busdays(purchase.dt.normalize(), estimated)
    # 예정 기간 내 (평일에 해당하는) 공휴일 수 = 공휴일 미반영 영업일 − 반영 영업일
    X["holidays_in_window"] = np.busday_count(
        purchase.dt.normalize().values.astype("datetime64[D]"),
        estimated.values.astype("datetime64[D]"),
    ) - X["promised_busdays"]

    # --- 운영 부하 ---
    X["orders_prev_7d"] = _rolling_count(purchase)
    X["orders_prev_7d_to_customer_state"] = _rolling_count(purchase, groups=df["customer_state"])

    if scenario == "B":
        carrier = df["order_delivered_carrier_date"]
        X["handover_days"] = (carrier - approved).dt.total_seconds() / 86400
        X["handover_hours_from_purchase"] = (carrier - purchase).dt.total_seconds() / 3600
        X["remaining_days_at_handover"] = (estimated - carrier.dt.normalize()).dt.days
        X["remaining_busdays_at_handover"] = _busdays(carrier.dt.normalize(), estimated)
        X["handover_share_of_window"] = (
            X["handover_hours_from_purchase"] / 24 / X["promised_days"].clip(lower=1)
        )
        X["handover_dow"] = carrier.dt.dayofweek

    if realtime:
        decision_col = "order_approved_at" if scenario == "A" else "order_delivered_carrier_date"
        rt = known_outcome_features(df, decision_col, prefix="kn")
        X = pd.concat([X, rt], axis=1)
        # 예상 여유: 약속 기간 − 같은 경로의 최근 실제 소요일 (음수일수록 위험)
        X["slack_vs_recent_lane"] = X["promised_days"] - X["kn_lane_total_mean"]
        if scenario == "B":
            X["slack_remaining_vs_recent_transit"] = (
                X["remaining_days_at_handover"] - X["kn_cs_transit_mean"])

    for c in CATEGORICAL_A:
        X[c] = X[c].astype("category")
    return X


REALTIME_COLS = [
    f"kn_{k}_{m}" for k in ["all", "cs", "lane"]
    for m in ["late_rate", "transit_mean", "total_mean", "n"]
] + [f"kn_{k}_{m}" for k in ["all", "cs"] for m in ["open_overdue", "open_overdue_share"]] + [
    "slack_vs_recent_lane"]


def feature_lists(scenario: str, realtime: bool = True, drop=()):
    num = NUMERIC_A + (NUMERIC_B_EXTRA if scenario == "B" else [])
    if realtime:
        num = num + REALTIME_COLS + (["slack_remaining_vs_recent_transit"] if scenario == "B" else [])
    num = [c for c in num if c not in drop]
    cat = [c for c in CATEGORICAL_A if c not in drop]
    return num, cat
