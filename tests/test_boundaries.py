"""경계 시점 테스트 (합성 데이터, 대회 CSV 없이 CI에서도 실행).

- 실시간 피처: 판단 시각과 '같은 시각'에 확정된 결과는 과거로 치지 않는다, 최근 14일 창의 시작은 포함·끝은 제외
- 신규 경로: 표본이 없으면 전체 최근 지연율(사전값)로 수축
- 평가 분할: 매주 재학습의 학습 표본과 그 주 평가 표본은 겹치지 않고, 학습 라벨은 재학습 시점 이전에 확정
- 약속 엔진: 기준 시점 이후 확정된 결과를 지워도 그 이전 약속일은 같다
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from src import config  # noqa: E402
from src.data import add_label  # noqa: E402
from src.realtime import known_outcome_features  # noqa: E402
from src.validation import period_mask, train_mask_at  # noqa: E402
from synthetic import make_orders  # noqa: E402

T = pd.Timestamp("2018-03-10 12:00")


def _order(oid, state, purchase, delivered, est, seller="SP", late=None):
    purchase, delivered, est = pd.Timestamp(purchase), pd.Timestamp(delivered), pd.Timestamp(est)
    return {"order_id": oid, "customer_state": state, "seller_states": seller,
            "order_purchase_timestamp": purchase, "order_approved_at": purchase,
            "order_delivered_carrier_date": purchase + pd.Timedelta(1, unit="D"),
            "order_delivered_customer_date": delivered, "order_estimated_delivery_date": est,
            "is_late": int(delivered.normalize() > est) if late is None else late}


def _frame(rows):
    return pd.DataFrame(rows).reset_index(drop=True)


def test_outcome_at_exact_decision_time_is_not_past():
    rows = [
        _order("q", "RJ", T, T + pd.Timedelta(5, unit="D"), "2018-03-30"),                  # 판단 대상 (승인 = T)
        _order("same_time", "RJ", "2018-03-01", T, "2018-03-05"),                           # T 와 같은 시각 수령 → 제외
        _order("just_before", "RJ", "2018-03-01", T - pd.Timedelta(1, unit="s"), "2018-03-20"),  # 1초 전 → 포함
    ]
    df = _frame(rows)
    rt = known_outcome_features(df, "order_approved_at", "kn")
    assert rt.loc[0, "kn_cs_n"] == 1
    assert rt.loc[0, "kn_cs_late_rate"] < 0.5  # 포함된 1건은 정시. 같은 시각의 지연 1건은 들어가지 않음


def test_14_day_window_start_inclusive_end_exclusive():
    start = T - pd.Timedelta(14, unit="D")
    rows = [
        _order("q", "MG", T, T + pd.Timedelta(5, unit="D"), "2018-03-30"),
        _order("at_start", "MG", "2018-02-01", start, "2018-03-01"),                                # 창 시작 정각 → 포함
        _order("before_start", "MG", "2018-02-01", start - pd.Timedelta(1, unit="s"), "2018-03-01"),  # 창 밖 → 제외
    ]
    rt = known_outcome_features(_frame(rows), "order_approved_at", "kn")
    assert rt.loc[0, "kn_cs_n"] == 1


def test_order_never_sees_its_own_outcome():
    df = add_label(make_orders(n=400, seed=3))
    rt = known_outcome_features(df, "order_delivered_carrier_date", "kn")
    own_late = df["is_late"].values.astype(float)
    # 자기 결과가 들어갔다면, 그 주문 하나만 바꿨을 때 자기 피처가 바뀐다 → 바꿔도 같아야 한다
    i = int(np.argmax(df["order_delivered_carrier_date"].values > np.datetime64("2018-02-20")))
    df2 = df.copy()
    df2.loc[i, "is_late"] = 1 - own_late[i]
    df2.loc[i, "order_delivered_customer_date"] = df2.loc[i, "order_delivered_customer_date"] + pd.Timedelta(30, unit="D")
    rt2 = known_outcome_features(df2, "order_delivered_carrier_date", "kn")
    assert np.allclose(rt.loc[i].values.astype(float), rt2.loc[i].values.astype(float), equal_nan=True)


def test_new_lane_shrinks_to_global_rate():
    rows = [_order("q", "AC", T, T + pd.Timedelta(9, unit="D"), "2018-04-05", seller="AM")]  # 북부→북부: 이력 없음
    for k in range(20):  # 다른 경로의 최근 결과 20건 (지연 5건)
        d = T - pd.Timedelta(2 + k * 0.3, unit="D")
        rows.append(_order(f"o{k}", "SP", d - pd.Timedelta(8, unit="D"), d, "2018-03-01" if k < 5 else "2018-03-25"))
    rt = known_outcome_features(_frame(rows), "order_approved_at", "kn")
    assert rt.loc[0, "kn_lane_n"] == 0
    assert np.isclose(rt.loc[0, "kn_lane_late_rate"], rt.loc[0, "kn_all_late_rate"])
    assert np.isclose(rt.loc[0, "kn_all_late_rate"], 5 / 20)


def test_weekly_train_and_eval_do_not_overlap():
    df = add_label(make_orders(n=1500, seed=1))
    starts = config.WEEKLY_RETRAIN_STARTS + [config.TEST_END]
    for s, e in zip(starts[:-1], starts[1:]):
        tr, wk = train_mask_at(df, s), period_mask(df, s, e)
        assert not (tr & wk).any()
        assert (df.loc[tr, "order_purchase_timestamp"] < pd.Timestamp(s)).all()
        assert (df.loc[tr, "order_estimated_delivery_date"] < pd.Timestamp(s).normalize()).all()  # 라벨 확정


def test_model_card_version_matches_code():
    from src.pipeline import MODEL_VERSION
    card = (Path(__file__).resolve().parents[1] / "docs" / "model_card.md").read_text(encoding="utf-8")
    assert f"모델 파일 버전 {MODEL_VERSION}" in card


def test_model_selection_never_touches_test_period():
    """2월 롤링 CV 폴드(모델·설정 선택)는 3월 평가 시작 전에 끝나고, 학습 라벨도 그 전에 확정된다."""
    test_start = pd.Timestamp(config.TEST_START)
    for fs, fe in config.CV_FOLDS:
        assert pd.Timestamp(fe) <= test_start
    df = add_label(make_orders(n=1500, seed=2))
    for fs, fe in config.CV_FOLDS:
        tr, va = train_mask_at(df, fs), period_mask(df, fs, fe)
        assert (df.loc[tr | va, "order_purchase_timestamp"] < test_start).all()
