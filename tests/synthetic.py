"""대회 데이터 없이 테스트·CI를 돌리기 위한 합성 주문 데이터 (대회 CSV와 같은 17개 컬럼).

실제 데이터의 구조만 흉내 낸다: 거리가 멀수록, 2월 '정체 기간'일수록 운송이 느려지고,
약속 기간은 거리를 반영하지만 정체는 반영하지 않는다.
"""
import numpy as np
import pandas as pd

from src import config

STATES = ["SP", "RJ", "MG", "BA", "CE", "PR", "RS", "SC", "GO", "PE"]
CATEGORIES = ["bed_bath_table", "health_beauty", "sports_leisure", "electronics", "toys"]


def make_orders(n=1500, seed=0, start="2018-01-01", days=90) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    purchase = pd.Timestamp(start) + pd.to_timedelta(np.sort(rng.uniform(0, days, n)), unit="D")
    cust = rng.choice(STATES, n, p=[0.4] + [0.6 / 9] * 9)
    seller = rng.choice(STATES[:4], n, p=[0.7, 0.1, 0.1, 0.1])
    lat = lambda s: np.array([config.STATE_COORDS[x][0] for x in s])  # noqa: E731
    dist = np.abs(lat(cust) - lat(seller)) * 111 + rng.uniform(0, 200, n)
    approved = purchase + pd.to_timedelta(rng.exponential(0.5, n), unit="D")
    promised = np.clip(np.round(8 + dist / 120 + rng.normal(0, 3, n)), 6, 45).astype(int)
    est = purchase.normalize() + pd.to_timedelta(promised, unit="D")
    carrier = approved + pd.to_timedelta(rng.gamma(2, 1.2, n), unit="D")
    congested = ((purchase >= "2018-02-05") & (purchase < "2018-03-10")).astype(float)
    transit = np.exp(np.log(3 + dist / 150) + 0.35 * congested + rng.normal(0, 0.45, n))
    delivered = carrier + pd.to_timedelta(transit, unit="D")
    items = rng.choice([1, 1, 1, 2, 3], n)
    return pd.DataFrame({
        "order_id": [f"o{i:05d}" for i in range(n)],
        "order_purchase_timestamp": purchase, "order_approved_at": approved,
        "order_estimated_delivery_date": est, "customer_state": cust,
        "order_item_count": items, "seller_count": 1,
        "product_categories": np.where(rng.random(n) < 0.03, None, rng.choice(CATEGORIES, n)),
        "seller_states": seller, "price_total": np.round(rng.gamma(2, 60, n) * items, 2),
        "freight_value_total": np.round(5 + dist / 100 + rng.gamma(2, 3, n), 2),
        "product_weight_g_total": rng.gamma(2, 800, n).round() * items,
        "product_length_cm_max": rng.integers(10, 80, n), "product_height_cm_max": rng.integers(2, 50, n),
        "product_width_cm_max": rng.integers(10, 60, n),
        "order_delivered_carrier_date": carrier, "order_delivered_customer_date": delivered,
    })
