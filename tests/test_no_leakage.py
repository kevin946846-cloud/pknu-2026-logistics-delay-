"""누수 검증: 실시간 피처를 무식한 방식(brute force)으로 다시 계산해 일치하는지, 그리고
학습 라벨 마스크가 판단 시점 이후 정보를 쓰지 않는지 확인한다.

    python -m pytest tests -q     (또는 python tests/test_no_leakage.py)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import add_label, load_raw  # noqa: E402
from src.realtime import known_outcome_features, label_known_mask  # noqa: E402
from src import config  # noqa: E402

pytestmark = pytest.mark.skipif(not config.RAW_PATH.exists(), reason="대회 데이터 없음 (data/raw/)")


def _df():
    return add_label(load_raw())


def test_realtime_features_use_only_past_outcomes():
    df = _df()
    rt = known_outcome_features(df, "order_approved_at", "kn")
    rng = np.random.default_rng(0)
    for i in rng.choice(df.index, 150, replace=False):
        t = df.at[i, "order_approved_at"]
        same = df["customer_state"] == df.at[i, "customer_state"]
        done = same & (df["order_delivered_customer_date"] < t) & (
            df["order_delivered_customer_date"] >= t - pd.Timedelta(14, unit="D"))
        assert i not in df.index[done]  # 자기 자신 제외
        assert rt.at[i, "kn_cs_n"] == done.sum()
        if done.sum():
            transit = (df.loc[done, "order_delivered_customer_date"]
                       - df.loc[done, "order_delivered_carrier_date"]).dt.total_seconds() / 86400
            assert np.isclose(rt.at[i, "kn_cs_transit_mean"], transit.mean())
        overdue = same & (df["order_purchase_timestamp"] < t) & (df["order_delivered_customer_date"] >= t) & (
            t.normalize() > df["order_estimated_delivery_date"])
        assert rt.at[i, "kn_cs_open_overdue"] == overdue.sum()


def test_training_labels_are_settled_at_cutoff():
    df = _df()
    for T in ["2018-02-12", "2018-03-01", "2018-03-22"]:
        m = label_known_mask(df, T)
        T = pd.Timestamp(T)
        assert (df.loc[m, "order_purchase_timestamp"] < T).all()
        # 정시 라벨은 T 이전에 수령 완료, 지연 라벨은 T 날짜 이전에 예정일이 지나 확정
        on_time = m & (df["is_late"] == 0)
        assert (df.loc[on_time, "order_delivered_customer_date"].dt.normalize() < T.normalize()).all()
        assert (df.loc[m & (df["is_late"] == 1), "order_estimated_delivery_date"] < T.normalize()).all()


def test_survival_targets_censor_at_cutoff():
    from src.survival import survival_targets
    df = _df()
    for T in ["2018-02-12", "2018-03-01"]:
        T = pd.Timestamp(T)
        use, lo, hi, done = survival_targets(df, "order_approved_at", T)
        t = df["order_approved_at"]
        assert (t[use] < T).all()
        # 완료 표시된 주문은 T 이전 수령, 나머지는 T 시점 경과시간에서 중도절단
        assert (df.loc[use & done, "order_delivered_customer_date"] < T).all()
        cens = use & ~done
        assert np.isinf(hi[cens]).all()
        elapsed = ((T - t[cens]).dt.total_seconds() / 86400).clip(lower=0.05).values
        assert np.allclose(lo[cens], elapsed)


if __name__ == "__main__":
    test_survival_targets_censor_at_cutoff()
    test_realtime_features_use_only_past_outcomes()
    test_training_labels_are_settled_at_cutoff()
    print("all leakage checks passed")
